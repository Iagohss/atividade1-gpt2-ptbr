"""Benchmark das otimizações do treino 1: tokens/s e memória de pico antes e depois, em rodadas curtas.

Uso:
  python benchmark.py --config configs/vanilla.toml --data-dir <corpus> --cache-dir <cache> --out <pasta>
                      [--passos 200] [--aquecimento 20] [--perfil]

Roda as configurações cumulativas de CONFIGURACOES, cada uma num processo próprio, com o cache do Inductor
frio, os mesmos lotes e a mesma inicialização. Grava em <pasta>: benchmark.csv (uma linha por configuração,
sobrescrito a cada execução), backends_sdpa.txt e, com --perfil, perfil_<config>.txt. Termina com erro se
alguma configuração falhar ou se a conferência do compile (C4) não passar.
"""
import argparse
import copy
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import warnings

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile

from gptbr.ambiente import registro_ambiente
from gptbr.dados import GPTDatasetTokens, TokenizadorUFCG, criar_loader_treino, permutacao, pre_tokenizar
from gptbr.modelo import construir_modelo
from train import agora, calc_loss_batch, criar_calc_loss, criar_otimizador, passo_treino

# Cada configuração liga uma otimização a mais que a anterior; a última repete a C0, para medir a deriva da GPU
CONFIGURACOES = [  # (nome, [modelo] atencao, [treino] amp, adamw_fused, compile)
    ("C0", "livro", False, False, False),
    ("C1", "livro", True, False, False),
    ("C2", "sdpa", True, False, False),
    ("C3", "sdpa", True, True, False),
    ("C4", "sdpa", True, True, True),
    ("C0_fim", "livro", False, False, False),
]
PASSOS_PERFIL = 10
COLUNAS = ["config", "atencao", "amp", "adamw_fused", "compile", "aquecimento", "passos", "tokens_s", "ms_passo",
           "primeiro_passo_s", "aquecimento_s", "mem_alocada_GiB", "mem_reservada_GiB", "loss_media", "escala_amp",
           "compile_dif_loss", "compile_pior_grad", "compile_ok", "smi_antes", "smi_depois",
           # as chaves de registro_ambiente()
           "python", "torch", "cuda", "triton", "tokenizers", "gpu", "capability", "threads", "impressao_digital"]


def config_da(cfg, i):
    """(nome, config) da i-ésima configuração: a config dada com a atenção e três chaves de [treino] trocadas."""
    nome, atencao, amp, adamw_fused, compilar = CONFIGURACOES[i]
    nova = copy.deepcopy(cfg)
    nova["modelo"]["atencao"] = atencao
    nova["treino"].update(amp=amp, adamw_fused=adamw_fused, compile=compilar)
    return nome, nova


def nvidia_smi():
    """Clock do SM, clock máximo, temperatura e potência da GPU 0; sem nvidia-smi, ou com erro, a mensagem."""
    try:
        r = subprocess.run(["nvidia-smi", "--id=0", "--format=csv,noheader",
                            "--query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw"],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as erro:
        return f"nvidia-smi falhou: {erro}"
    return r.stdout.strip() if r.returncode == 0 else f"nvidia-smi saiu com {r.returncode}: {(r.stdout + r.stderr).strip()}"


def categoria(kernel):
    """Categoria de um kernel da GPU pelo nome; a ordem dos testes importa."""
    n = kernel.lower()
    if "fmha" in n or "attention" in n:  # o memory-efficient do SDPA (fmha_cutlassF/B), Flash ou cuDNN
        return "atenção (kernel do SDPA)"
    if "softmax" in n and "log" not in n:  # a softmax de scores/√head_dim da atenção do livro
        return "atenção (softmax do livro)"
    if "log_softmax" in n or "logsoftmax" in n or "nll_loss" in n:
        return "cross-entropy"
    if "gemm" in n or "gemv" in n or "splitkreduce" in n:  # cuBLAS: matmuls das Linear e da atenção do livro
        return "GEMM"
    if "multi_tensor_apply" in n or "adam" in n:  # AdamW foreach ou fused, norma do clip e unscale_ do GradScaler
        return "otimizador, clip e unscale"
    return "elementwise e outros"


def perfilar(nome, um_passo, inicio, cuda, pasta):
    """PASSOS_PERFIL passos sob o torch.profiler: tempo próprio por categoria de kernel e sincronizações."""
    atividades = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])  # em CPU, pedir CUDA só avisa
    with profile(activities=atividades) as prof:
        t0 = agora()
        for passo in range(inicio, inicio + PASSOS_PERFIL):
            um_passo(passo)
        parede_ms = 1000 * (agora() - t0) / PASSOS_PERFIL
    # Só as linhas de kernel: somar também as de operador contaria cada kernel duas vezes
    por_categoria = {}
    for evento in prof.events():
        if evento.device_type == torch.autograd.DeviceType.CUDA and not evento.is_user_annotation:
            c = categoria(evento.name)
            por_categoria[c] = por_categoria.get(c, 0.0) + evento.self_device_time_total / 1000 / PASSOS_PERFIL
    gpu_ms = sum(por_categoria.values())
    medias = prof.key_averages()
    linhas = [f"Perfil de {nome}: {PASSOS_PERFIL} passos sob o torch.profiler ({', '.join(a.name for a in atividades)})",
              f"tempo de parede por passo (com o profiler): {parede_ms:.2f} ms",
              f"tempo de GPU por passo (soma das linhas de kernel): {gpu_ms:.2f} ms",
              "tempo próprio na GPU por categoria, por passo:"]
    for c, ms in sorted(por_categoria.items(), key=lambda par: -par[1]):
        linhas.append(f"  {c}: {ms:.2f} ms ({100 * ms / gpu_ms if gpu_ms else 0:.1f}%)")
    # Sincronização não é tempo de GPU: é a CPU esperando a GPU, e impede a CPU de enfileirar o passo seguinte
    linhas.append(f"sincronizações nos {PASSOS_PERFIL} passos (chamadas e tempo próprio de CPU):")
    for chave in ("aten::item", "cudaStreamSynchronize"):
        achados = [m for m in medias if m.key == chave]
        chamadas, ms = (achados[0].count, achados[0].self_cpu_time_total / 1000) if achados else (0, 0.0)
        linhas.append(f"  {chave}: {chamadas} chamadas, {ms:.2f} ms")
    # O backend do SDPA que rodou: quem lança o kernel é a op interna (ex.: aten::_efficient_attention_forward); a
    # externa (aten::_scaled_dot_product_efficient_attention) tem tempo próprio zero e iria para o fim da tabela
    atencao = [f"{m.key} ({m.count})" for m in medias if "attention" in m.key.lower() or "fmha" in m.key.lower()]
    linhas.append("ops e kernels de atenção (chamadas): " + ("; ".join(atencao) if atencao else "nenhum"))
    ordem = "self_device_time_total" if cuda else "self_cpu_time_total"  # em CPU não há tempo de GPU
    linhas += ["", f"key_averages() inteira, por {ordem} (o tempo total contaria os kernels dos filhos duas vezes):",
               medias.table(sort_by=ordem, row_limit=-1)]
    with open(os.path.join(pasta, f"perfil_{nome}.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")


def conferir_compile(model, calc_loss, scaler, input_batch, target_batch):
    """|Δloss| e o pior ‖g_comp − g_eager‖ / ‖g_eager‖ entre a calc_loss_batch eager e a compilada.

    Mesmo lote e mesmos pesos, sem dropout (eval). As duas rodam sob autocast fp16, com o backward fora dele e a
    loss escalada pelo GradScaler, como no passo de treino. A loss é a total (no MoE, com a auxiliar). A norma é a do
    tensor inteiro: há gradientes zero. Um gradiente None conta como zero, e um tensor com ‖g_eager‖ = 0 (ex.: um
    especialista que nenhum token do lote escolheu) exige ‖g_comp‖ = 0, sem dividir 0 por 0.
    """
    model.eval()
    resultados = []
    for funcao in (calc_loss_batch, calc_loss):
        model.zero_grad(set_to_none=True)
        with torch.autocast(input_batch.device.type, dtype=torch.float16):
            loss, _ = funcao(input_batch, target_batch, model)
        scaler.scale(loss).backward()
        resultados.append((loss.item(), [torch.zeros_like(p) if p.grad is None else p.grad.clone()
                                         for p in model.parameters()]))
    (loss_eager, g_eager), (loss_comp, g_comp) = resultados
    erros = []
    for ge, gc in zip(g_eager, g_comp):
        if ge.norm() == 0:  # um NaN em ge cai no else: NaN == 0 é falso
            erros.append(torch.where(gc.norm() == 0, 0.0, float("inf")))
        else:
            erros.append((gc - ge).norm() / ge.norm())
    # torch.max, e não o max do Python, que ignora um NaN fora da 1ª posição: NaN tem de reprovar (NaN <= 1e-2 é falso)
    pior = torch.stack(erros).max().item()
    return abs(loss_comp - loss_eager), pior


def medir(args, i):
    """Mede a i-ésima configuração (num processo próprio) e acrescenta a linha dela ao benchmark.csv."""
    with open(args.config, "rb") as f:
        nome, cfg = config_da(tomllib.load(f), i)
    treino = cfg["treino"]
    cuda = torch.cuda.is_available()
    dispositivo = "cuda" if cuda else "cpu"
    print(f"=== {nome}: atencao={cfg['modelo']['atencao']} amp={treino['amp']} "
          f"adamw_fused={treino['adamw_fused']} compile={treino['compile']}", flush=True)

    # Como no train.py: os primeiros lotes da permutação da semente e a mesma inicialização em todas as configurações
    tokenizador = TokenizadorUFCG(os.path.join(args.data_dir, "tokenizer_16k", "tokenizer.json"))
    contexto, batch_size = cfg["modelo"]["context_length"], treino["batch_size"]
    ds = GPTDatasetTokens(pre_tokenizar(os.path.join(args.data_dir, "train.txt"), tokenizador, args.cache_dir),
                          contexto, contexto)
    total = len(ds) // batch_size
    warmup_steps = int(treino["warmup_frac"] * total)  # o LR e o clip dos primeiros passos do treino de verdade
    lotes = iter(criar_loader_treino(ds, permutacao(len(ds), cfg["seed"]), batch_size, pular=0))
    torch.manual_seed(cfg["seed"])
    model = construir_modelo(cfg).to(dispositivo)
    optimizer = criar_otimizador(model, treino["weight_decay"], treino["adamw_fused"])
    scaler = torch.amp.GradScaler(dispositivo, enabled=treino["amp"])
    calc_loss = criar_calc_loss(treino["compile"])  # a mesma do train.py, criada uma vez neste processo
    model.train()

    def um_passo(passo):
        input_batch, target_batch = next(lotes)
        return passo_treino(model, calc_loss, optimizer, scaler, input_batch.to(dispositivo),
                            target_batch.to(dispositivo), passo, treino, warmup_steps, total)[1]  # a loss

    # 1. Aquecimento fora da janela; o 1º passo inclui a compilação e é cronometrado à parte
    t0 = agora()
    um_passo(0)
    primeiro_passo_s = agora() - t0
    for passo in range(1, args.aquecimento):
        um_passo(passo)
    aquecimento_s = agora() - t0
    smi_antes = nvidia_smi() if cuda else None
    # 2. O pico de memória passa a contar daqui
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    # 3. Janela medida, entre agora() (synchronize + perf_counter): sem validação, checkpoint, geração nem .item()
    soma_loss = torch.zeros((), device=dispositivo)
    t0 = agora()
    for passo in range(args.aquecimento, args.aquecimento + args.passos):
        soma_loss += um_passo(passo)
    segundos = agora() - t0
    # 4. Logo depois da janela: memória de pico, loss média (sanidade, com um .item() só) e nvidia-smi
    linha = {"config": nome, "atencao": cfg["modelo"]["atencao"], "amp": treino["amp"],
             "adamw_fused": treino["adamw_fused"], "compile": treino["compile"],
             "aquecimento": args.aquecimento, "passos": args.passos,
             "tokens_s": args.passos * batch_size * contexto / segundos,
             "ms_passo": 1000 * segundos / args.passos,
             "primeiro_passo_s": primeiro_passo_s, "aquecimento_s": aquecimento_s,
             "mem_alocada_GiB": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
             "mem_reservada_GiB": torch.cuda.max_memory_reserved() / 2**30 if cuda else None,
             "loss_media": soma_loss.item() / args.passos,
             "escala_amp": scaler.get_scale() if treino["amp"] else None,
             "smi_antes": smi_antes, "smi_depois": nvidia_smi() if cuda else None,
             **registro_ambiente()}
    # 5. Perfil, ainda em model.train()
    if args.perfil:
        perfilar(nome, um_passo, args.aquecimento + args.passos, cuda, args.out)
    # 6. Só no C4 e por último: a conferência põe o modelo em eval e compila outro grafo, o que sujaria a memória
    # de pico e o perfil
    if treino["compile"]:
        input_batch, target_batch = next(lotes)
        dif_loss, pior_grad = conferir_compile(model, calc_loss, scaler, input_batch.to(dispositivo),
                                               target_batch.to(dispositivo))
        linha.update(compile_dif_loss=dif_loss, compile_pior_grad=pior_grad,
                     compile_ok=dif_loss <= 1e-3 and pior_grad <= 1e-2)
    with open(os.path.join(args.out, "benchmark.csv"), "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, COLUNAS).writerow(linha)
    print(f"{nome}: {linha['tokens_s']:,.0f} tokens/s | {linha['ms_passo']:.1f} ms/passo | 1º passo "
          f"{primeiro_passo_s:.1f} s" + (f" | pico alocado {linha['mem_alocada_GiB']:.2f} GiB, reservado "
                                          f"{linha['mem_reservada_GiB']:.2f} GiB" if cuda else "")
          + (f" | conferência do compile: {linha['compile_ok']}" if treino["compile"] else ""), flush=True)


def sondar_backends_sdpa(cfg, caminho):
    """Que backends do SDPA rodam no treino (fp16, dropout, backward) e na validação (fp32, sem dropout)."""
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    b, t, h = cfg["treino"]["batch_size"], cfg["modelo"]["context_length"], cfg["modelo"]["n_heads"]
    d = cfg["modelo"]["emb_dim"] // h
    backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION,
                SDPBackend.MATH]  # o SDPBackend não é iterável
    linhas = [f"q, k e v de forma ({b}, {h}, {t}, {d}), vindos de view + transpose como no módulo; {dispositivo}"]
    for caso, dtype, dropout_p in [("treino", torch.float16, 0.1), ("validação", torch.float32, 0.0)]:
        treinando = caso == "treino"
        for backend in backends:
            q, k, v = [torch.randn(b, t, h * d, device=dispositivo, dtype=dtype, requires_grad=treinando)
                       .view(b, t, h, d).transpose(1, 2) for _ in range(3)]
            with warnings.catch_warnings(record=True) as avisos:
                warnings.simplefilter("always")
                try:
                    with sdpa_kernel(backend):
                        saida = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p,
                                                                                 is_causal=True)
                        if treinando:
                            saida.sum().backward()
                    resultado = "ok"
                except RuntimeError as erro:
                    resultado = str(erro).splitlines()[0]  # "No available kernel...": o motivo vem nos avisos
            linhas.append(f"{caso}, {backend.name}: {resultado}")
            linhas += [f"    aviso: {aviso.message}" for aviso in avisos]
    with open(caminho, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print("\n".join(linhas))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Mede tokens/s e memória de pico das otimizações do treino 1.")
    parser.add_argument("--config", required=True, help="arquivo TOML de configs/ (ex.: configs/vanilla.toml)")
    parser.add_argument("--data-dir", required=True, help="pasta com train.txt e tokenizer_16k/")
    parser.add_argument("--cache-dir", required=True, help="pasta do cache .npy da pré-tokenização")
    parser.add_argument("--out", required=True, help="pasta de saída do benchmark")
    parser.add_argument("--passos", type=int, default=200, help="passos medidos de cada configuração")
    parser.add_argument("--aquecimento", type=int, default=20, help="passos antes da janela medida")
    parser.add_argument("--perfil", action="store_true",
                        help=f"grava o perfil de {PASSOS_PERFIL} passos de cada configuração")
    parser.add_argument("--indice", type=int, help=argparse.SUPPRESS)  # uso interno: o processo de uma configuração
    args = parser.parse_args(argv)
    assert args.aquecimento >= 1 and args.passos >= 1
    if args.indice is not None:
        medir(args, args.indice)
        return

    os.makedirs(args.out, exist_ok=True)
    caminho_csv = os.path.join(args.out, "benchmark.csv")
    with open(caminho_csv, "w", newline="", encoding="utf-8") as f:  # sobrescreve: nunca mistura duas máquinas
        csv.DictWriter(f, COLUNAS).writeheader()
    falhas = []
    for i, (nome, *_) in enumerate(CONFIGURACOES):
        # Um processo por configuração, com um cache do Inductor novo e vazio: o tempo de compilação é o real
        cache = tempfile.mkdtemp(prefix=f"inductor_{nome}_")
        cmd = [sys.executable, os.path.abspath(__file__), *(sys.argv[1:] if argv is None else argv), "--indice", str(i)]
        r = subprocess.run(cmd, env=dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache))
        shutil.rmtree(cache, ignore_errors=True)
        if r.returncode:
            falhas.append(f"{nome} saiu com o código {r.returncode}")
    with open(args.config, "rb") as f:
        sondar_backends_sdpa(tomllib.load(f), os.path.join(args.out, "backends_sdpa.txt"))

    with open(caminho_csv, encoding="utf-8") as f:
        linhas = {linha["config"]: linha for linha in csv.DictReader(f)}
    if "C4" in linhas and linhas["C4"]["compile_ok"] != "True":
        falhas.append(f"conferência do compile no C4: |Δloss| = {linhas['C4']['compile_dif_loss']}, "
                      f"pior gradiente relativo = {linhas['C4']['compile_pior_grad']}")
    if falhas:
        sys.exit("FALHOU:\n  " + "\n  ".join(falhas))
    print(f"OK: {len(linhas)} configurações em {caminho_csv}")


if __name__ == "__main__":
    main()
