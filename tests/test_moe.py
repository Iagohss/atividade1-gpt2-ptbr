"""Testes da Etapa 2: a camada MoE, as contagens e os FLOPs, a loss com a auxiliar, os logs e o compile no MoE."""
import copy
import csv
import hashlib
import json
import math
import os
import tomllib

import pytest
import torch

import benchmark
import evaluate
import train
from gptbr.checkpoint import listar_checkpoints
from gptbr.dados import GPTDatasetTokens, criar_loader_treino, criar_loader_val, permutacao, pre_tokenizar
from gptbr.metricas import avaliar, tabela_bytes_por_token
from gptbr.modelo import FeedForward, MoEFeedForward, construir_modelo, contar_parametros
from train import (COLUNAS, calc_loss_batch, colunas_moe, criar_calc_loss, criar_otimizador, estatisticas_carga,
                   linha_moe, passo_treino)

CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
MOE = {"n_especialistas": 8, "top_k": 2, "hidden_especialista": 8, "alpha_aux": 0.01}  # E = 8, k = 2


def ler_config(caminho):
    with open(caminho, "rb") as f:
        return tomllib.load(f)


def com_moe(cfg, **moe):
    """Cópia da config com a tabela [modelo.moe] dada."""
    nova = copy.deepcopy(cfg)
    nova["modelo"]["moe"] = moe
    return nova


def lote():
    return torch.randint(0, 16000, (2, 8, 32), generator=torch.Generator().manual_seed(0))


# Camada MoE

def test_forward_igual_a_referencia_token_a_token():
    torch.manual_seed(0)
    moe = MoEFeedForward(16, MOE)
    x = torch.randn(2, 5, 16)
    esperado = torch.zeros_like(x)
    with torch.no_grad():
        y = moe(x)
        for b in range(2):
            for t in range(5):  # para cada token: softmax completa, top-k, renormaliza e soma ponderada
                probs = torch.softmax(moe.roteador(x[b, t]), dim=-1)
                pesos, idx = probs.topk(2)
                pesos = pesos / pesos.sum()
                esperado[b, t] = sum(w * moe.especialistas[i](x[b, t]) for w, i in zip(pesos, idx))
    torch.testing.assert_close(y, esperado)


def test_um_especialista_top1_e_o_feedforward_do_livro():
    torch.manual_seed(0)
    ff = FeedForward({"emb_dim": 16})
    moe = MoEFeedForward(16, {"n_especialistas": 1, "top_k": 1, "hidden_especialista": 64, "alpha_aux": 0.0})
    moe.especialistas[0].load_state_dict(ff.layers.state_dict())  # a mesma estrutura: Linear, GELU, Linear
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        assert torch.equal(moe(x), ff(x))  # um especialista com peso 1: a mesma conta, bit a bit


def test_tres_passos_com_dropout_iguais_ao_vanilla(config_cpu):
    # 1 especialista, top-1, a dimensão oculta do vanilla e os pesos do FFN copiados: a ce de 3 passos de treino é a
    # do vanilla bit a bit. Prova as condições das máscaras de dropout: o mesmo estado do RNG (o fork_rng), o mesmo
    # modo (eager), nenhuma operação aleatória no MoE e os mesmos dropouts na mesma ordem
    cfg = ler_config(config_cpu)
    treino = {**cfg["treino"], "amp": False}  # fp32
    um = com_moe(cfg, n_especialistas=1, top_k=1, hidden_especialista=4 * cfg["modelo"]["emb_dim"], alpha_aux=0.0)
    losses = {}
    for nome, config in [("vanilla", cfg), ("moe", um)]:
        torch.manual_seed(cfg["seed"])
        model = construir_modelo(config)  # em modo train: dropout ligado
        if nome == "vanilla":
            ffs = [copy.deepcopy(bloco.ff.layers.state_dict()) for bloco in model.trf_blocks]
        else:
            for bloco, ff in zip(model.trf_blocks, ffs):
                bloco.ff.especialistas[0].load_state_dict(ff)
        optimizer = criar_otimizador(model, treino["weight_decay"], treino["adamw_fused"])
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        lotes = torch.Generator().manual_seed(0)
        losses[nome] = []
        for passo in range(3):
            x, y = torch.randint(0, 16000, (2, 8, 32), generator=lotes)
            # warmup_steps = 3: sem clip nos 3 passos (o roteador a mais mudaria só a ordem da soma da norma)
            losses[nome].append(passo_treino(model, calc_loss_batch, optimizer, scaler, x, y, passo, treino,
                                             warmup_steps=3, total=3)[1])
    assert all(torch.equal(a, b) for a, b in zip(losses["vanilla"], losses["moe"]))


def test_pesos_do_topk_somam_1():
    torch.manual_seed(0)
    _, _, pesos, idx = MoEFeedForward(16, MOE).rotear(torch.randn(10, 16))
    assert pesos.shape == idx.shape == (10, 2)
    torch.testing.assert_close(pesos.sum(dim=-1), torch.ones(10))


class Infinito(torch.nn.Module):
    """Um especialista cuja saída estourou, como num overflow em fp16."""
    def forward(self, x):
        return torch.full_like(x, float("inf"))


def test_inf_num_especialista_nao_escolhido_nao_muda_a_saida():
    torch.manual_seed(0)
    moe = MoEFeedForward(16, MOE)
    x = torch.randn(1, 3, 16)  # 3 tokens escolhem no máximo 6 dos 8 especialistas
    with torch.no_grad():
        antes = moe(x)
        escolhidos = set(moe.rotear(x.reshape(-1, 16))[3].flatten().tolist())
        livre = next(i for i in range(8) if i not in escolhidos)
        moe.especialistas[livre] = Infinito()
        depois = moe(x)
    assert torch.equal(antes, depois)  # multiplicar o inf por um peso 0 daria NaN


def test_aux_confere_com_a_conta_a_mao():
    # 4 tokens, E = 4, k = 2, e o roteador é a identidade: os logits são as próprias entradas
    moe = MoEFeedForward(4, {"n_especialistas": 4, "top_k": 2, "hidden_especialista": 2, "alpha_aux": 0.01})
    with torch.no_grad():
        moe.roteador.weight.copy_(torch.eye(4))
    logits = [[2.0, 1.0, 0.0, 0.0],   # 1ª escolha 0, 2ª escolha 1
              [0.0, 3.0, 1.0, 0.0],   # 1ª 1, 2ª 2
              [1.0, 0.5, 0.0, -1.0],  # 1ª 0, 2ª 1
              [0.0, 0.5, 2.0, 1.0]]   # 1ª 2, 2ª 3
    moe(torch.tensor([logits]))
    # À mão: f pela 1ª escolha = (2, 1, 1, 0) / 4; P_i = média das softmax completas; aux = E · Σ f_i · P_i
    probs = [[math.exp(v) / sum(math.exp(u) for u in linha) for v in linha] for linha in logits]
    P = [sum(p[i] for p in probs) / 4 for i in range(4)]
    f = [2 / 4, 1 / 4, 1 / 4, 0 / 4]
    assert moe.aux.item() == pytest.approx(4 * sum(fi * Pi for fi, Pi in zip(f, P)), rel=1e-6)
    assert moe.conta_1a.tolist() == [2, 1, 1, 0] and moe.carga.tolist() == [2, 3, 2, 1]


def test_roteador_zerado_da_aux_1_com_todos_os_tokens_no_mesmo_par():
    moe = MoEFeedForward(16, MOE)
    with torch.no_grad():
        moe.roteador.weight.zero_()
        moe(torch.randn(1, 6, 16))
    assert moe.aux.item() == 1.0  # P uniforme: aux = E · Σ f_i / E = 1 para qualquer f
    assert moe.carga.count_nonzero().item() == 2  # e o topk empata: todos os tokens vão para o mesmo par


def test_entropia_normalizada_da_carga_em_dois_especialistas_e_um_terco_sem_nan():
    estat = estatisticas_carga(torch.tensor([[1.0, 1.0, 0, 0, 0, 0, 0, 0]]))[0]  # f = [0,5; 0,5; 0; ...]
    entropia, cv, max_media, abaixo = estat[8:]
    assert not torch.isnan(estat).any()
    torch.testing.assert_close(entropia, torch.tensor(1 / 3))  # log 2 / log 8
    torch.testing.assert_close(cv, torch.tensor(math.sqrt(3)))  # com o desvio-padrão populacional
    assert max_media.item() == 4.0 and abaixo.item() == 6.0


def test_linha_do_moe_csv_poe_cada_numero_na_coluna_do_seu_nome():
    # 2 camadas: a 0 com a carga [0,5; 0,5; 0; ...] e a 1 uniforme, no treino e no val
    conta = torch.tensor([[1.0, 1.0, 0, 0, 0, 0, 0, 0], [1.0] * 8])
    roteamento = {"conta_1a": conta.tolist(), "carga": [[2.0, 2.0, 0, 0, 0, 0, 0, 0], [2.0] * 8],
                  "entropia_roteador": [0.25, 0.35], "peso_1a": [0.75, 0.85]}
    texto = linha_moe(7, 1792, torch.tensor(1.5), conta, roteamento)
    linha = dict(zip(colunas_moe(2, 8), texto.rstrip("\n").split(",")))
    assert (linha["passo"], linha["tokens"], float(linha["aux"])) == ("7", "1792", 1.5)
    for p in ("c", "val_c"):  # o veredito de colapso lê as colunas pelo nome
        assert float(linha[f"{p}0_entropia"]) == pytest.approx(1 / 3)
        assert float(linha[f"{p}1_entropia"]) == pytest.approx(1.0)
        assert float(linha[f"{p}0_cv"]) == pytest.approx(math.sqrt(3)) and float(linha[f"{p}1_cv"]) == pytest.approx(0)
        assert float(linha[f"{p}0_max_media"]) == 4.0 and float(linha[f"{p}0_abaixo"]) == 6.0
        assert float(linha[f"{p}0_f1"]) == 0.5 and float(linha[f"{p}1_abaixo"]) == 0.0
    assert [float(linha[f"val_c{c}_{nome}"]) for c in (0, 1) for nome in ("carga0", "entropia_roteador", "peso_1a")] \
        == [2.0, 0.25, 0.75, 2.0, 0.35, 0.85]
    # Fora dos pontos de validação, as colunas val_ ficam vazias
    sem_val = dict(zip(colunas_moe(2, 8), linha_moe(8, 2048, torch.tensor(1.0), conta, None).rstrip("\n").split(",")))
    assert all(sem_val[c] == "" for c in sem_val if c.startswith("val_")) and sem_val["c0_entropia"] != ""


def test_roteador_em_fp32_sob_autocast_fp16():
    torch.manual_seed(0)
    moe = MoEFeedForward(16, MOE)
    with torch.autocast("cpu", dtype=torch.float16):
        logits, probs, pesos, _ = moe.rotear(torch.randn(4, 16))
        controle = moe.especialistas[0](torch.randn(4, 16))
    assert logits.dtype == probs.dtype == pesos.dtype == torch.float32
    assert controle.dtype == torch.float16  # o autocast estava ligado: os especialistas rodam em fp16


# Modelo e parâmetros

def test_troca_do_ff_mantem_pesos_e_rng_do_vanilla_e_camadas_diferentes(cfg_base):
    torch.manual_seed(123)
    vanilla = construir_modelo(cfg_base)
    rng_vanilla = torch.get_rng_state()
    torch.manual_seed(123)
    moe = construir_modelo(com_moe(cfg_base, n_especialistas=8, top_k=2, hidden_especialista=512, alpha_aux=0.01))
    assert torch.equal(torch.get_rng_state(), rng_vanilla)  # o RNG da CPU termina no mesmo estado
    p_vanilla, p_moe = dict(vanilla.named_parameters()), dict(moe.named_parameters())
    fora_do_ff = [k for k in p_vanilla if ".ff." not in k]  # embeddings, atenção, LayerNorms e cabeça
    assert len(fora_do_ff) == 41 and all(torch.equal(p_vanilla[k], p_moe[k]) for k in fora_do_ff)
    blocos = list(moe.trf_blocks)
    assert all(isinstance(bloco.ff, MoEFeedForward) for bloco in blocos)
    for a, b in zip(blocos, blocos[1:]):  # camadas diferentes começam diferentes
        assert not torch.equal(a.ff.roteador.weight, b.ff.roteador.weight)
        assert not torch.equal(a.ff.especialistas[0][0].weight, b.ff.especialistas[0][0].weight)


@pytest.mark.parametrize("nome, esperado", [
    ("vanilla.toml", dict(totais=11_414_016, ativos_por_token=11_414_016, ffn_totais=2_102_272, ffn_ativos=2_102_272,
                          flops_por_token_teoricos=15_532_032, flops_por_token_executados=15_532_032)),
    ("moe_ativos.toml", dict(totais=17_733_120, ativos_por_token=11_423_232, ffn_totais=8_421_376,
                             ffn_ativos=2_111_488, flops_por_token_teoricos=15_548_416,
                             flops_por_token_executados=28_131_328)),
    ("moe_totais.toml", dict(totais=11_429_376, ativos_por_token=9_847_296, ffn_totais=2_117_632, ffn_ativos=535_552,
                             flops_por_token_teoricos=12_402_688, flops_por_token_executados=15_548_416)),
])
def test_contagens_e_flops_da_config_base(nome, esperado):
    cfg = ler_config(os.path.join(CONFIGS, nome))
    n = contar_parametros(construir_modelo(cfg), cfg["modelo"]["context_length"])
    assert {k: n[k] for k in esperado} == esperado


def test_roteador_decai_e_nenhum_bias_decai():
    model = construir_modelo(ler_config(os.path.join(CONFIGS, "moe_ativos.toml")))
    com_decay, _ = criar_otimizador(model, 0.1, adamw_fused=True).param_groups
    decai = {id(p) for p in com_decay["params"]}
    nomes = dict(model.named_parameters())
    assert all(id(nomes[f"trf_blocks.{c}.ff.roteador.weight"]) in decai for c in range(4))  # 2 dimensões: decai
    assert not [n for n, p in nomes.items() if n.endswith(".bias") and id(p) in decai]
    assert all(id(p) in decai for n, p in nomes.items() if ".especialistas." in n and n.endswith(".weight"))


# Loss, logs e compile

def test_loss_soma_alpha_vezes_a_aux_de_cada_camada(config_cpu_moe):
    cfg = ler_config(config_cpu_moe)
    x, y = lote()
    for alpha in (0.0, 0.5):
        torch.manual_seed(cfg["seed"])
        model = construir_modelo(com_moe(cfg, **{**cfg["modelo"]["moe"], "alpha_aux": alpha})).eval()
        loss, ce = calc_loss_batch(x, y, model)
        aux = sum(m.aux for m in model.modules() if isinstance(m, MoEFeedForward))
        if alpha == 0.0:
            assert torch.equal(loss, ce)
        else:
            torch.testing.assert_close(loss - ce, alpha * aux)


def test_loss_compilada_igual_a_eager_no_moe(config_cpu_moe):
    cfg = ler_config(config_cpu_moe)
    torch._dynamo.reset()  # isola o teste dos grafos compilados por outros testes
    torch.manual_seed(cfg["seed"])
    model = construir_modelo(cfg).eval()  # sem dropout: o dropout compilado usa outro gerador
    x, y = lote()
    compilada = criar_calc_loss(compilar=True)
    # fp32: as mesmas contas em outra ordem; tolerância declarada de 1e-5 (relativa e absoluta), na loss e na ce
    torch.testing.assert_close(compilada(x, y, model), calc_loss_batch(x, y, model), rtol=1e-5, atol=1e-5)
    # Sob autocast fp16, com o backward fora dele: a conferência do benchmark e da célula da Etapa 2 do notebook
    dif_loss, pior_grad = benchmark.conferir_compile(model, compilada, torch.amp.GradScaler("cpu"), x, y)
    assert dif_loss <= 1e-3 and pior_grad <= 1e-2


def test_conferencia_do_compile_com_gradiente_zero(config_cpu_moe):
    # Com 1 especialista e α = 0, o gradiente do roteador é exatamente zero (a softmax de um logit só é constante)
    cfg = ler_config(config_cpu_moe)
    torch.manual_seed(cfg["seed"])
    model = construir_modelo(com_moe(cfg, n_especialistas=1, top_k=1, hidden_especialista=16, alpha_aux=0.0))
    x, y = lote()
    # Zero no eager e zero no outro: passa, sem dividir 0 por 0
    assert benchmark.conferir_compile(model, calc_loss_batch, torch.amp.GradScaler("cpu"), x, y)[1] == 0.0

    def com_gradiente_no_roteador(input_batch, target_batch, model):
        model.trf_blocks[0].ff.roteador.weight.register_hook(lambda grad: grad + 1.0)
        return calc_loss_batch(input_batch, target_batch, model)

    # Zero no eager e não zero no outro: reprova
    pior = benchmark.conferir_compile(model, com_gradiente_no_roteador, torch.amp.GradScaler("cpu"), x, y)[1]
    assert pior == float("inf")


def test_ambiente_jsonl_traz_o_sha256_da_permutacao(treino_completo, corpus_mini, tokenizador, config_cpu):
    cfg = ler_config(config_cpu)
    contexto = cfg["modelo"]["context_length"]
    ids = pre_tokenizar(str(corpus_mini / "train.txt"), tokenizador, str(corpus_mini / "cache"))
    n_janelas = len(GPTDatasetTokens(ids, contexto, contexto))
    esperado = hashlib.sha256(permutacao(n_janelas, cfg["seed"]).numpy().tobytes()).hexdigest()
    with open(treino_completo / "ambiente.jsonl", encoding="utf-8") as f:
        sessoes = [json.loads(linha) for linha in f]
    assert sessoes and all(s["sha256_permutacao"] == esperado for s in sessoes)


def test_treino_moe_grava_o_log_com_a_ce_e_o_moe_csv(treino_moe_completo, corpus_mini, tokenizador, config_cpu_moe):
    cfg = ler_config(config_cpu_moe)
    with open(treino_moe_completo / "log.csv", encoding="utf-8") as f:
        log = list(csv.DictReader(f))
    with open(treino_moe_completo / "moe.csv", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        moe = list(leitor)
    assert list(log[0]) == COLUNAS  # as colunas de sempre
    # As colunas da A3, contadas à parte: passo, tokens e aux, mais, por camada (L = 2, E = 4), 4 f_i e 4 estatísticas
    # no treino e 4 f_i, 4 estatísticas, 4 contagens das k escolhas, a entropia do roteador e o peso da 1ª no val
    assert len(leitor.fieldnames) == 3 + 2 * (4 + 4) + 2 * (4 + 4 + 4 + 2) == 47
    assert {"aux", "c1_f3", "c1_entropia", "c1_cv", "c1_max_media", "c1_abaixo", "val_c1_f3", "val_c1_carga3",
            "val_c1_entropia_roteador", "val_c1_peso_1a"} <= set(leitor.fieldnames)
    assert all(0.5 <= float(moe[-1][f"val_c{c}_peso_1a"]) <= 1 for c in range(2))  # a última linha tem validação
    assert [linha["passo"] for linha in moe] == [linha["passo"] for linha in log]  # uma linha por linha do log
    # As estatísticas do val aparecem exatamente nas linhas dos pontos de validação
    assert ([linha["passo"] for linha in moe if linha["val_c0_entropia"]]
            == [linha["passo"] for linha in log if linha["val_loss"]])
    # train_loss é a ce: refaz o 1º passo (mesma seed, mesmo lote e o mesmo dropout) e compara com ce e loss
    contexto, batch_size = cfg["modelo"]["context_length"], cfg["treino"]["batch_size"]
    ds = GPTDatasetTokens(pre_tokenizar(str(corpus_mini / "train.txt"), tokenizador, str(corpus_mini / "cache")),
                          contexto, contexto)
    x, y = next(iter(criar_loader_treino(ds, permutacao(len(ds), cfg["seed"]), batch_size, pular=0)))
    torch.manual_seed(cfg["seed"])
    model = construir_modelo(cfg)  # em modo train, como no 1º passo do train.py
    with torch.autocast("cpu", dtype=torch.float16):
        loss, ce = calc_loss_batch(x, y, model)
    assert float(log[0]["train_loss"]) == ce.item() != loss.item()


def test_avaliar_do_moe_devolve_o_roteamento_e_a_loss_sem_a_aux(config_cpu_moe, config_cpu, ids_val, tokenizador):
    cfg = ler_config(config_cpu_moe)
    torch.manual_seed(cfg["seed"])
    model = construir_modelo(cfg)
    ds = GPTDatasetTokens(ids_val[:10 * 32 + 1], 32, 32)
    tabela = tabela_bytes_por_token(tokenizador)
    r = avaliar(model, criar_loader_val(ds, 4), tabela)  # lotes de 4, 4 e 2 janelas: 320 posições
    rot = r["roteamento"]
    k = cfg["modelo"]["moe"]["top_k"]
    assert [sum(c) for c in rot["conta_1a"]] == [320, 320] and [sum(c) for c in rot["carga"]] == [k * 320] * 2
    assert all(0 < h <= math.log(4) for h in rot["entropia_roteador"])  # entre 0 e log E
    assert all(0.5 <= p <= 1 for p in rot["peso_1a"])  # o maior dos 2 pesos renormalizados
    # A val_loss é só a cross-entropy: a mesma soma, lote a lote, sem a auxiliar
    model.eval()
    with torch.no_grad():
        soma = sum(torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum").item()
                   for x, y in criar_loader_val(ds, 4))
    assert r["loss"] == soma / 320
    torch.manual_seed(cfg["seed"])
    assert avaliar(construir_modelo(ler_config(config_cpu)), criar_loader_val(ds, 4), tabela)["roteamento"] is None


def test_evaluate_le_o_final_de_um_moe(treino_moe_completo, corpus_mini, capsys):
    evaluate.main(["--ckpt", str(treino_moe_completo / "final.pt"), "--arquivo", str(corpus_mini / "val.txt"),
                   "--tokenizer", str(corpus_mini / "tokenizer_16k" / "tokenizer.json")])
    saida = dict(linha.split(": ", 1) for linha in capsys.readouterr().out.splitlines())
    with open(treino_moe_completo / "log.csv", encoding="utf-8") as f:
        ultima = list(csv.DictReader(f))[-1]
    # O modelo é reconstruído pela config salva no final.pt e repete a validação do último passo
    assert float(saida["loss"]) == float(ultima["val_loss"]) and float(saida["bpb"]) == float(ultima["val_bpb"])


def test_train_loss_nao_finita_encerra_o_treino(tmp_path, treinar, config_cpu_moe, monkeypatch):
    original = train.passo_treino

    def com_nan(*args, **kwargs):
        lr, ce, grad_norm = original(*args, **kwargs)
        return lr, ce * float("nan"), grad_norm  # como uma loss que divergiu

    monkeypatch.setattr(train, "passo_treino", com_nan)
    config = tmp_path / "teste_cpu_moe_ckpt1.toml"  # checkpoint a cada passo: o 1º passo gravaria um
    texto = open(config_cpu_moe, encoding="utf-8").read().replace("ckpt_every = 4", "ckpt_every = 1")
    assert "ckpt_every = 1" in texto
    config.write_text(texto, encoding="utf-8")
    saida = tmp_path / "saida"
    with pytest.raises(SystemExit, match="não finita"):
        treinar(saida, config=config)
    with open(saida / "log.csv", encoding="utf-8") as f:
        log = list(csv.DictReader(f))
    with open(saida / "moe.csv", encoding="utf-8") as f:
        moe = list(csv.DictReader(f))
    assert len(log) == len(moe) == 1 and log[0]["train_loss"] == "nan"  # a linha com NaN ficou registrada
    assert not listar_checkpoints(saida / "ckpt")  # e o treino parou antes do checkpoint
