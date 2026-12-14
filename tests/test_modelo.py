import copy
import tomllib

import pytest
import torch

from gptbr.dados import GPTDatasetTokens
from gptbr.modelo import MultiHeadAttention, MultiHeadAttentionSDPA, construir_modelo, contar_parametros
from train import calc_loss_batch, criar_otimizador, passo_treino


def com_atencao(cfg, atencao):
    """Cópia da config com a atenção trocada."""
    nova = copy.deepcopy(cfg)
    nova["modelo"]["atencao"] = atencao
    return nova


def test_shapes(cfg_base):
    model = construir_modelo(cfg_base)
    x = torch.randint(0, 16000, (2, 256))
    assert model(x).shape == (2, 256, 16000)


@pytest.mark.parametrize("atencao", ["livro", "sdpa"])
def test_mascara_causal(cfg_base, atencao):
    torch.manual_seed(123)
    model = construir_modelo(com_atencao(cfg_base, atencao)).eval()  # eval: sem dropout, a saída depende só da entrada
    x = torch.randint(0, 16000, (1, 256))
    t = 100
    x2 = x.clone()
    x2[0, t + 1] = (x[0, t + 1] + 1) % 16000  # muda só o token t+1
    with torch.no_grad():
        antes, depois = model(x), model(x2)
    assert torch.equal(antes[:, :t + 1], depois[:, :t + 1])  # os logits até t não veem o futuro
    assert not torch.equal(antes[:, t + 1], depois[:, t + 1])


def test_contagem_de_parametros_da_base(cfg_base):
    n = contar_parametros(construir_modelo(cfg_base))
    assert n["totais"] == n["ativos_por_token"] == 11_414_016
    assert n["sem_embeddings"] == 7_252_480  # a cabeça de saída conta: não há weight tying
    assert n["sem_embeddings_e_cabeca"] == 3_156_480


def test_loss_inicial(cfg_base, ids_val):
    torch.manual_seed(123)
    model = construir_modelo(cfg_base).eval()
    ds = GPTDatasetTokens(ids_val, 256, 256)
    x = torch.stack([ds[i][0] for i in range(8)])
    y = torch.stack([ds[i][1] for i in range(8)])
    with torch.no_grad():
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    # Não é ln(16000) = 9,68: a init padrão do nn.Linear dá logits com variância ~1/3,
    # e a loss esperada fica ~ln V + σ²/2 = 9,85 (o notebook do professor mostra 9,86)
    assert 9.7 < loss < 10.0


def test_sdpa_igual_a_atencao_do_livro_em_eval():
    torch.manual_seed(123)
    livro = MultiHeadAttention(d_in=256, d_out=256, context_length=256, dropout=0.1, num_heads=4).eval()
    sdpa = MultiHeadAttentionSDPA(d_in=256, d_out=256, dropout=0.1, num_heads=4).eval()
    sdpa.load_state_dict({k: v for k, v in livro.state_dict().items() if k != "mask"})
    x = torch.randn(2, 256, 256)
    with torch.no_grad():
        torch.testing.assert_close(sdpa(x), livro(x))  # outro kernel, mesma conta: iguais até o arredondamento


def test_troca_da_atencao_mantem_pesos_contagem_e_rng(cfg_base):
    resultados = {}
    for atencao in ("livro", "sdpa"):
        torch.manual_seed(123)
        model = construir_modelo(com_atencao(cfg_base, atencao))
        resultados[atencao] = (model, dict(model.named_parameters()), torch.get_rng_state())
    (m_livro, p_livro, rng_livro), (m_sdpa, p_sdpa, rng_sdpa) = resultados["livro"], resultados["sdpa"]
    assert all(isinstance(bloco.att, MultiHeadAttentionSDPA) for bloco in m_sdpa.trf_blocks)
    assert p_livro.keys() == p_sdpa.keys() and all(torch.equal(p_livro[k], p_sdpa[k]) for k in p_livro)
    assert contar_parametros(m_livro)["totais"] == contar_parametros(m_sdpa)["totais"] == 11_414_016
    # A troca não consome o RNG global: o dropout do 1º passo parte do mesmo ponto nas duas atenções
    assert torch.equal(rng_livro, rng_sdpa)


def test_tres_passos_com_dropout_iguais_nas_duas_atencoes(config_cpu):
    # [modelo] da teste_cpu.toml, com head_dim 16. Em CPU, a SDPA com dropout cai no backend math, que consome o
    # RNG como o dropout do livro e multiplica q e k por head_dim**-0.25 = 0,5, exato em binário. Com head_dim 64
    # (0,3535...), os pesos diferem no último bit e só o assert_close passaria.
    with open(config_cpu, "rb") as f:
        cfg = tomllib.load(f)
    treino = {**cfg["treino"], "amp": False}  # fp32
    resultados = []
    for atencao in ("livro", "sdpa"):
        torch.manual_seed(cfg["seed"])
        model = construir_modelo(com_atencao(cfg, atencao))  # em modo train: dropout ligado
        optimizer = criar_otimizador(model, treino["weight_decay"], treino["adamw_fused"])
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        lotes = torch.Generator().manual_seed(0)
        losses = []
        for passo in range(3):
            x, y = torch.randint(0, 16000, (2, 8, 32), generator=lotes)
            losses.append(passo_treino(model, calc_loss_batch, optimizer, scaler, x, y, passo, treino,
                                       warmup_steps=1, total=3)[1])
        resultados.append((losses, dict(model.named_parameters())))
    (losses_livro, p_livro), (losses_sdpa, p_sdpa) = resultados
    assert all(torch.equal(a, b) for a, b in zip(losses_livro, losses_sdpa))
    assert all(torch.equal(p_livro[k], p_sdpa[k]) for k in p_livro)
