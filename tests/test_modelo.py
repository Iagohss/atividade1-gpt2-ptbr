import copy
import os
import tomllib

import pytest
import torch

from gptbr.dados import GPTDatasetTokens
from gptbr.modelo import (MultiHeadAttention, MultiHeadAttentionRoPE, MultiHeadAttentionSDPA, apply_rope,
                          compute_rope_params, construir_modelo, contar_parametros)
from train import calc_loss_batch, criar_otimizador, passo_treino

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def com_atencao(cfg, atencao):
    """Cópia da config com a atenção trocada."""
    nova = copy.deepcopy(cfg)
    nova["modelo"]["atencao"] = atencao
    return nova


def com_rope(cfg):
    """Cópia da config com rope = true: a configs/rope.toml (tests/test_configs.py confere)."""
    nova = copy.deepcopy(cfg)
    nova["modelo"]["rope"] = True
    return nova


def test_shapes(cfg_base):
    model = construir_modelo(cfg_base)
    x = torch.randint(0, 16000, (2, 256))
    assert model(x).shape == (2, 256, 16000)


@pytest.mark.parametrize("atencao", ["livro", "sdpa", "rope"])
def test_mascara_causal(cfg_base, atencao):
    torch.manual_seed(123)
    cfg = com_rope(cfg_base) if atencao == "rope" else com_atencao(cfg_base, atencao)  # o RoPE só existe com a SDPA
    model = construir_modelo(cfg).eval()  # eval: sem dropout, a saída depende só da entrada
    x = torch.randint(0, 16000, (1, 256))
    t = 100
    x2 = x.clone()
    x2[0, t + 1] = (x[0, t + 1] + 1) % 16000  # muda só o token t+1
    with torch.no_grad():
        antes, depois = model(x), model(x2)
    assert torch.equal(antes[:, :t + 1], depois[:, :t + 1])  # os logits até t não veem o futuro
    assert not torch.equal(antes[:, t + 1], depois[:, t + 1])


def test_contagem_de_parametros_da_base(cfg_base):
    n = contar_parametros(construir_modelo(cfg_base), 256)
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
    assert contar_parametros(m_livro, 256)["totais"] == contar_parametros(m_sdpa, 256)["totais"] == 11_414_016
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


# Treino 4: RoPE

def test_rope_roda_em_256_512_e_1024(cfg_base):
    torch.manual_seed(123)
    model = construir_modelo(com_rope(cfg_base)).eval()
    x = torch.randint(0, 16000, (1, 1024))
    with torch.no_grad():
        em_256 = model(x[:, :256])
        for n in (256, 512, 1024):
            logits = model(x[:, :n])
            assert logits.shape == (1, n, 16000) and torch.isfinite(logits).all()
            # Sem tabela de posições e com a máscara causal, as 256 primeiras posições veem o mesmo que no contexto 256
            torch.testing.assert_close(logits[:, :256], em_256)


def test_rope_o_produto_qk_depende_so_da_distancia():
    # O mesmo q e o mesmo k nas 1024 posições: o score das posições m e n é (R_m q)·(R_n k) = q·R_(n−m) k, igual ao
    # longo de cada diagonal (n − m fixo). Em float64, para a igualdade valer até o arredondamento
    n, head_dim = 1024, 64
    cos, sin = compute_rope_params(head_dim, context_length=n, dtype=torch.float64)
    q, k = torch.randn(2, 1, 1, 1, head_dim, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    queries = apply_rope(q.expand(1, 1, n, head_dim), cos, sin)
    keys = apply_rope(k.expand(1, 1, n, head_dim), cos, sin)
    scores = (queries @ keys.transpose(2, 3))[0, 0]  # scores[m, n] = (R_m q)·(R_n k)
    for d in (1, 255, 700):
        torch.testing.assert_close(scores[d:, d:], scores[:-d, :-d])  # as duas posições deslocadas de d
    torch.testing.assert_close(torch.diagonal(scores), (q * k).sum().expand(n))  # na mesma posição, o q·k sem giro
    # Na atenção: trocar a ordem dos tokens 0 e 1 muda a saída da posição 2 só com o RoPE (sem ele, a atenção não vê
    # posição); e, com a mesma entrada em todas as posições, a saída é igual em todas, porque os values não giram
    torch.manual_seed(123)
    x = torch.randn(1, 3, 256)
    constante = torch.randn(1, 1, 256).expand(1, 512, 256)
    for classe, muda in ((MultiHeadAttentionSDPA, False), (MultiHeadAttentionRoPE, True)):
        att = classe(d_in=256, d_out=256, dropout=0.0, num_heads=4).eval()
        with torch.no_grad():
            assert torch.allclose(att(x)[:, 2], att(x[:, [1, 0, 2]])[:, 2], atol=1e-6) != muda
            saida = att(constante)
        torch.testing.assert_close(saida, saida[:, :1].expand(1, 512, 256))


def test_rope_tira_so_o_pos_emb(cfg_base):
    modelos = []
    for cfg in (cfg_base, com_rope(cfg_base)):
        torch.manual_seed(123)
        modelos.append(construir_modelo(cfg))
    vanilla, rope = modelos
    n = contar_parametros(rope, 256)
    assert n["totais"] == n["ativos_por_token"] == 11_414_016 - 256 * 256 == 11_348_480
    assert n["sem_embeddings"] == 7_252_480  # o mesmo do vanilla: só a tabela de posições saiu
    # Mesma seed, mesmos pesos iniciais fora do pos_emb; cos e sin (persistent=False) não entram no state_dict
    p_vanilla, p_rope = vanilla.state_dict(), rope.state_dict()
    assert set(p_vanilla) - set(p_rope) == {"pos_emb.weight"} and set(p_rope) <= set(p_vanilla)
    assert all(torch.equal(p_rope[k], p_vanilla[k]) for k in p_rope)
    # O state_dict do vanilla não mudou: o final.pt registrado carrega com strict, como no evaluate.py
    final = torch.load(os.path.join(RAIZ, "runs", "vanilla", "final.pt"), map_location="cpu", weights_only=True)
    construir_modelo(final["config"]).load_state_dict(final["modelo"])
