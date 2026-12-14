"""Treino do GPT-2 do livro com o loop do Apêndice D, precisão mista, log em CSV e retomada exata.

As otimizações do treino 1 (AMP fp16, SDPA, AdamW fused e torch.compile) são ligadas pela config.

Uso:
  python train.py --config configs/vanilla.toml --data-dir <corpus> --cache-dir <cache> --out <saída> [--resume] [--max-steps N]

Tudo da execução fica em <saída>: log.csv, ambiente.jsonl, parametros.json, ckpt/, final.pt,
final.sha256 e amostras.txt, e nos MoE também o moe.csv. Com --resume, o mesmo comando inicia (se não há
checkpoint) ou retoma.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import sys
import time
import tomllib

import torch
import torch._functorch.config  # sem este import, torch._functorch.config não existe como atributo

from gptbr.ambiente import registro_ambiente
from gptbr.checkpoint import (carregar_ultimo_checkpoint, estado_treino, listar_checkpoints,
                              restaurar_treino, salvar_atomico, salvar_checkpoint)
from gptbr.dados import (GPTDatasetTokens, TokenizadorUFCG, criar_loader_treino, criar_loader_val,
                         permutacao, pre_tokenizar, sha256_arquivo)
from gptbr.metricas import avaliar, tabela_bytes_por_token
from gptbr.modelo import MoEFeedForward, construir_modelo, contar_parametros, generate_text_simple

PROMPTS = ["Nos últimos anos,", "Este trabalho tem como objetivo", "No contexto brasileiro,"]
# Log em CSV, que o enunciado aceita (p. 4)
COLUNAS =["passo", "tokens", "lr", "train_loss", "val_loss", "val_ppl", "val_bpb", "grad_norm",
           "escala_amp", "tokens_s", "mem_pico_GiB", "tempo_s"]
# Critério de colapso (decidido em 2026-12-14): um especialista com f_i abaixo disto conta como sem carga
LIMIAR_COLAPSO = 0.01


def lr_no_passo(passo, peak_lr, initial_lr, min_lr, warmup_steps, total_training_steps):
    """LR do passo 0-based `passo` (o global_step do Apêndice D): warmup linear e depois cosseno."""
    # Fórmulas de appendix_d.py:37-53 como função pura: na retomada, o LR sai só do passo
    if passo < warmup_steps:
        lr_increment = (peak_lr - initial_lr) / warmup_steps
        return initial_lr + passo * lr_increment
    progress = (passo - warmup_steps) / (total_training_steps - warmup_steps)
    return min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def pontos_validacao(total):
    """Passos concluídos em que a validação roda: 10%, 20%, ..., 100% do treino."""
    return {k * total // 10 for k in range(1, 11)}


def criar_otimizador(model, weight_decay, adamw_fused):
    """AdamW com weight decay só nos tensores de 2+ dimensões (matrizes e embeddings)."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    sem_decay = [p for p in model.parameters() if p.dim() < 2]  # biases e scale/shift das LayerNorms
    # Sem lr aqui: como no Apêndice D, o laço escreve o LR de cada passo nos grupos.
    # fused=True faz o passo inteiro num kernel; None deixa o padrão (foreach na CUDA), e False forçaria o for-loop
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": sem_decay, "weight_decay": 0.0}],
                             fused=True if adamw_fused else None)


def calc_loss_batch(input_batch, target_batch, model):
    """O calc_loss_batch do livro (cap. 5) sem o .to(device), devolvendo (loss, ce): os lotes já chegam no dispositivo.

    No vanilla, loss = ce. Num MoE, a loss soma α · aux de cada camada (no Switch, a auxiliar entra por camada),
    com a aux que cada MoEFeedForward guardou no forward.
    """
    logits = model(input_batch)
    ce = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    loss = ce
    for m in model.modules():
        if isinstance(m, MoEFeedForward):
            loss = loss + m.alpha_aux * m.aux
    return loss, ce


def criar_calc_loss(compilar):
    """A calc_loss_batch eager ou compilada, criada uma vez por processo e passada ao passo_treino."""
    if not compilar:
        return calc_loss_batch
    assert hasattr(torch._functorch.config, "backward_pass_autocast"), (
        f"torch {torch.__version__}: o compile com AMP precisa da opção backward_pass_autocast (torch 2.9+)")
    # O backward roda fora do autocast, como na receita AMP: a doc de AMP 2.15 manda usar "off" nesse caso
    torch._functorch.config.backward_pass_autocast = "off"
    # Compila a função (forward + cross-entropy), e não o módulo: o Inductor funde também a loss, e o model
    # segue eager na validação, na geração e no checkpoint (state_dict sem o prefixo _orig_mod.)
    return torch.compile(calc_loss_batch)


def passo_treino(model, calc_loss, optimizer, scaler, input_batch, target_batch, passo, treino, warmup_steps,
                 total):
    """Um passo do laço do Apêndice D com precisão mista; devolve o LR, a cross-entropy (sem .item()) e a norma do
    gradiente."""
    optimizer.zero_grad(set_to_none=True)
    lr = lr_no_passo(passo, treino["peak_lr"], treino["initial_lr"], treino["min_lr"], warmup_steps, total)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    with torch.autocast(input_batch.device.type, dtype=torch.float16, enabled=treino["amp"]):
        loss, ce = calc_loss(input_batch, target_batch, model)  # forward e loss, eager ou compilados
    scaler.scale(loss).backward()  # fora do autocast, como na receita AMP
    scaler.unscale_(optimizer)  # o clip tem de ver os gradientes sem a escala do AMP
    # Como no Apêndice D: clip só a partir do fim do warmup; com inf, a chamada só mede a norma
    max_norm = treino["max_norm"] if passo >= warmup_steps else float("inf")
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    scaler.step(optimizer)  # pula a atualização se houver inf/NaN nos gradientes
    scaler.update()
    return lr, ce.detach(), grad_norm  # a ce, e não a loss: no log, a train_loss do MoE se compara com a do vanilla


def diferencas_config(salva, atual, prefixo=""):
    """Chaves com valores diferentes entre duas configs (dicts aninhados, como os do TOML)."""
    difs = []
    for chave in sorted(salva.keys() | atual.keys()):
        a, b = salva.get(chave), atual.get(chave)
        if isinstance(a, dict) and isinstance(b, dict):
            difs += diferencas_config(a, b, f"{prefixo}{chave}.")
        elif a != b:
            difs.append(f"{prefixo}{chave}: checkpoint={a!r}, config={b!r}")
    return difs


def agora():
    """Relógio de parede; com CUDA, antes espera a GPU terminar o trabalho já enfileirado."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def campo(x):
    """Float do CSV com repr: relido, dá exatamente o mesmo número; None vira campo vazio."""
    return "" if x is None else repr(float(x))


def colunas_moe(n_camadas, E):
    """Colunas do moe.csv: aux média e, por camada, a carga no intervalo de treino e, nos pontos de validação, no val."""
    carga = [f"f{i}" for i in range(E)] + ["entropia", "cv", "max_media", "abaixo"]
    val = carga + [f"carga{i}" for i in range(E)] + ["entropia_roteador", "peso_1a"]
    return (["passo", "tokens", "aux"] + [f"c{c}_{nome}" for c in range(n_camadas) for nome in carga]
            + [f"val_c{c}_{nome}" for c in range(n_camadas) for nome in val])


def estatisticas_carga(conta):
    """Por camada, de contagens (camadas × E): f, entropia normalizada, CV, máx/média e especialistas abaixo do limiar."""
    f = conta / conta.sum(dim=1, keepdim=True)  # cada linha soma 1
    entropia = torch.special.entr(f).sum(dim=1) / math.log(f.shape[1])  # entr(0) = 0; com f.log(), um f_i = 0 daria NaN
    media = f.mean(dim=1)
    cv = f.std(dim=1, correction=0) / media  # desvio-padrão populacional: no colapso total, CV = √(E − 1)
    abaixo = (f < LIMIAR_COLAPSO).sum(dim=1).to(f.dtype)
    return torch.cat([f, torch.stack([entropia, cv, f.max(dim=1).values / media, abaixo], dim=1)], dim=1)


def linha_moe(passos, tokens, aux_media, conta_treino, roteamento):
    """Uma linha do moe.csv. roteamento: o do avaliar no ponto de validação; None fora dele (colunas val_ vazias)."""
    valores = torch.cat([aux_media.view(1), estatisticas_carga(conta_treino).flatten()]).tolist()  # um .tolist() só
    campos = [str(passos), str(tokens)] + [campo(v) for v in valores]
    if roteamento is not None:
        val = torch.cat([estatisticas_carga(torch.tensor(roteamento["conta_1a"], dtype=torch.float64)),
                         torch.tensor(roteamento["carga"], dtype=torch.float64),
                         torch.tensor([roteamento["entropia_roteador"], roteamento["peso_1a"]], dtype=torch.float64).T],
                        dim=1)
        campos += [campo(v) for v in val.flatten().tolist()]
    campos += [""] * (len(colunas_moe(*conta_treino.shape)) - len(campos))
    return ",".join(campos) + "\n"


def main(argv=None):
    t_sessao = agora()
    parser = argparse.ArgumentParser(description="Treina o GPT-2 do livro com a config dada.")
    parser.add_argument("--config", required=True, help="arquivo TOML de configs/")
    parser.add_argument("--data-dir", required=True, help="pasta com train.txt, val.txt e tokenizer_16k/")
    parser.add_argument("--cache-dir", required=True, help="pasta do cache .npy da pré-tokenização")
    parser.add_argument("--out", required=True, help="pasta de saída da execução")
    parser.add_argument("--resume", action="store_true",
                        help="retoma do checkpoint mais recente; sem checkpoint, começa do zero")
    parser.add_argument("--max-steps", type=int,
                        help="para quando os passos concluídos (somando as sessões) chegam a N: simula uma queda")
    args = parser.parse_args(argv)
    ambiente = registro_ambiente()
    print(f"impressão digital: {ambiente['impressao_digital']}", flush=True)

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    treino = cfg["treino"]
    # Todo checkpoint cai num passo com linha no CSV, com o acumulador da train_loss zerado
    assert treino["ckpt_every"] % treino["log_every"] == 0

    dir_ckpt = os.path.join(args.out, "ckpt")
    caminho_log = os.path.join(args.out, "log.csv")
    caminho_moe = os.path.join(args.out, "moe.csv")
    caminho_final = os.path.join(args.out, "final.pt")
    if os.path.exists(caminho_final):
        sys.exit(f"{caminho_final} já existe: o checkpoint final não é sobrescrito.")
    if not args.resume and (os.path.exists(caminho_log) or listar_checkpoints(dir_ckpt)):
        sys.exit(f"{args.out} já tem log.csv ou checkpoint: use --resume para continuar.")
    os.makedirs(dir_ckpt, exist_ok=True)
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

    # Dados: 1 época de janelas sem sobreposição (stride = contexto), na ordem de uma permutação fixa
    tokenizador = TokenizadorUFCG(os.path.join(args.data_dir, "tokenizer_16k", "tokenizer.json"))
    contexto, batch_size = cfg["modelo"]["context_length"], treino["batch_size"]
    ids_treino = pre_tokenizar(os.path.join(args.data_dir, "train.txt"), tokenizador, args.cache_dir)
    ids_val = pre_tokenizar(os.path.join(args.data_dir, "val.txt"), tokenizador, args.cache_dir)
    ds_treino = GPTDatasetTokens(ids_treino, contexto, contexto)
    val_loader = criar_loader_val(GPTDatasetTokens(ids_val, contexto, contexto), batch_size)
    total = len(ds_treino) // batch_size  # passos de 1 época (o drop_last descarta o lote incompleto)
    warmup_steps = int(treino["warmup_frac"] * total)
    assert warmup_steps >= 1
    pontos_val = pontos_validacao(total)
    perm = permutacao(len(ds_treino), cfg["seed"])
    sha_perm = hashlib.sha256(perm.numpy().tobytes()).hexdigest()
    bytes_por_token = tabela_bytes_por_token(tokenizador)

    # Modelo, otimizador, GradScaler e função de perda: o mesmo código em CPU e GPU
    torch.manual_seed(cfg["seed"])
    model = construir_modelo(cfg).to(dispositivo)
    optimizer = criar_otimizador(model, treino["weight_decay"], treino["adamw_fused"])
    scaler = torch.amp.GradScaler(dispositivo, enabled=treino["amp"])
    calc_loss = criar_calc_loss(treino["compile"])  # o compile de fato acontece na 1ª chamada
    moes = [m for m in model.modules() if isinstance(m, MoEFeedForward)]  # as camadas MoE; vazio no vanilla

    passos, tokens_vistos, tempo_anterior = 0, 0, 0.0
    texto_log = ",".join(COLUNAS) + "\n"
    texto_moe = ",".join(colunas_moe(len(moes), moes[0].E)) + "\n" if moes else None  # no vanilla, sem moe.csv
    caminho_ckpt = None
    if args.resume and listar_checkpoints(dir_ckpt):
        caminho_ckpt, estado = carregar_ultimo_checkpoint(dir_ckpt)
        print(f"Retomando de {caminho_ckpt}")
        difs = diferencas_config(estado["config"], cfg)
        if estado["sha256_permutacao"] != sha_perm:
            difs.append("SHA-256 da permutação dos lotes diferente do salvo")
        if estado["sha256_tokenizador"] != tokenizador.sha256:
            difs.append("SHA-256 do tokenizer.json diferente do salvo")
        if difs:
            sys.exit("A retomada não confere com o checkpoint:\n  " + "\n  ".join(difs))
        restaurar_treino(estado, model, optimizer, scaler)  # depois de construir tudo; o RNG por último
        passos, tokens_vistos, tempo_anterior = estado["passos_concluidos"], estado["tokens_vistos"], estado["tempo_s"]
        texto_log, texto_moe = estado["log_csv"], estado["moe_csv"]
    with open(caminho_log, "w", encoding="utf-8") as f:
        f.write(texto_log)  # descarta as linhas posteriores ao checkpoint: esses passos serão refeitos
    if moes:
        with open(caminho_moe, "w", encoding="utf-8") as f:
            f.write(texto_moe)  # como o log.csv

    # Registros da sessão
    cuda = dispositivo == "cuda"
    with open(os.path.join(args.out, "ambiente.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "data_hora": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "passo_inicial": passos,
            "checkpoint": caminho_ckpt,
            "sha256_permutacao": sha_perm,  # confere que execuções diferentes viram os mesmos lotes
            **ambiente,  # versões, GPU, threads e impressão digital do código
        }, ensure_ascii=False) + "\n")
    grupos = {nome: {"tensores": len(g["params"]), "parametros": sum(p.numel() for p in g["params"])}
              for nome, g in zip(["com_decay", "sem_decay"], optimizer.param_groups)}
    with open(os.path.join(args.out, "parametros.json"), "w", encoding="utf-8") as f:
        json.dump({**contar_parametros(model, contexto), **grupos}, f, indent=2)

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model.train()
    soma_loss, n_soma = torch.zeros((), device=dispositivo), 0
    soma_aux, conta_treino = 0, 0  # só nos MoE: somas do intervalo da aux das camadas e das contagens da 1ª escolha
    with open(caminho_log, "a", encoding="utf-8") as log:
        t_intervalo = agora()
        loader = criar_loader_treino(ds_treino, perm, batch_size, pular=passos)
        for passo, (input_batch, target_batch) in enumerate(loader, start=passos):
            if args.max_steps is not None and passo >= args.max_steps:
                return  # simula uma queda: fica só o que o cronograma de checkpoints já salvou
            input_batch, target_batch = input_batch.to(dispositivo), target_batch.to(dispositivo)
            lr, ce, grad_norm = passo_treino(model, calc_loss, optimizer, scaler, input_batch, target_batch,
                                             passo, treino, warmup_steps, total)
            soma_loss += ce  # sem .item() por passo, que forçaria sincronizar com a GPU
            n_soma += 1
            if moes:  # o que cada camada MoE guardou no forward do passo, somado no device
                soma_aux = soma_aux + sum(m.aux.detach() for m in moes)
                conta_treino = conta_treino + torch.stack([m.conta_1a for m in moes])
            tokens_vistos += input_batch.numel()
            passos = passo + 1

            if passos % treino["log_every"] and passos not in pontos_val and passos != total:
                continue
            # Ordem: validação (se for ponto) -> linhas dos CSVs -> checkpoint
            tokens_s = n_soma * input_batch.numel() / (agora() - t_intervalo)  # só os passos de treino
            val = {"loss": None, "ppl": None, "bpb": None, "roteamento": None}
            if passos in pontos_val:
                val = avaliar(model, val_loader, bytes_por_token)
            train_loss = soma_loss.item() / n_soma
            linha = ",".join([str(passos), str(tokens_vistos), campo(lr), campo(train_loss),
                              campo(val["loss"]), campo(val["ppl"]), campo(val["bpb"]), campo(grad_norm),
                              campo(scaler.get_scale() if treino["amp"] else None), campo(tokens_s),
                              campo(torch.cuda.max_memory_allocated() / 2**30 if cuda else None),
                              campo(tempo_anterior + agora() - t_sessao)]) + "\n"
            log.write(linha)
            log.flush()
            texto_log += linha
            if moes:
                linha = linha_moe(passos, tokens_vistos, soma_aux / (n_soma * len(moes)), conta_treino,
                                  val["roteamento"])
                with open(caminho_moe, "a", encoding="utf-8") as f:
                    f.write(linha)
                texto_moe += linha
                soma_aux, conta_treino = 0, 0
            print(f"passo {passos}/{total} | lr {lr:.3e} | train {train_loss:.4f}"
                  + (f" | val {val['loss']:.4f} (bpb {val['bpb']:.4f})" if val["loss"] is not None else "")
                  + f" | {tokens_s:,.0f} tokens/s", flush=True)
            # Treino que não converge: a linha com a loss não finita já está gravada; sem parar aqui, o GradScaler
            # pularia todos os passos seguintes e o treino gastaria a cota até o fim
            if not math.isfinite(train_loss):
                sys.exit(f"train_loss não finita ({train_loss}) no passo {passos}: o treino divergiu. A linha está "
                         f"no log.csv; nenhum checkpoint foi gravado depois dela.")
            soma_loss, n_soma = torch.zeros((), device=dispositivo), 0
            if passos % treino["ckpt_every"] == 0 or passos == total:
                salvar_checkpoint(dir_ckpt, estado_treino(
                    model, optimizer, scaler, passos, tokens_vistos, tempo_anterior + agora() - t_sessao,
                    cfg, sha_perm, tokenizador.sha256, texto_log, texto_moe))
            t_intervalo = agora()

    if args.max_steps is not None and passos >= args.max_steps:
        return  # --max-steps igual ao total: a queda simulada vem antes do final.pt
    # Fim do treino: pesos finais com SHA-256 e amostras gulosas dos prompts fixos
    assert passos == total
    salvar_atomico({"modelo": model.state_dict(), "config": cfg, "sha256_tokenizador": tokenizador.sha256},
                   caminho_final)
    with open(os.path.join(args.out, "final.sha256"), "w", encoding="utf-8") as f:
        f.write(f"{sha256_arquivo(caminho_final)}  final.pt\n")  # formato do sha256sum
    model.eval()
    with open(os.path.join(args.out, "amostras.txt"), "w", encoding="utf-8") as f:
        for prompt in PROMPTS:
            idx = torch.tensor([tokenizador.encode(prompt)], device=dispositivo)
            saida = generate_text_simple(model, idx, max_new_tokens=50, context_size=contexto)
            f.write(f"--- {prompt}\n{tokenizador.decode(saida[0].tolist())}\n\n")
    print(f"Fim do treino: {caminho_final}")


if __name__ == "__main__":
    main()
