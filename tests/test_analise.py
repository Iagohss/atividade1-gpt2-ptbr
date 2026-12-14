"""Testes do analisar_moe.py: categorias de token, mapa posição -> documento, dump e análise num modelo minúsculo."""
import json
import shutil

import numpy as np
import pytest

import analisar_moe
from gptbr.dados import GPTDatasetTokens, pre_tokenizar


def test_categorias_numa_frase_com_os_cinco_casos(tokenizador):
    texto = "Segundo (SILVA, 2010) o desenvolvimento de 12 casos."
    ids = np.asarray(tokenizador.encode(texto) + [tokenizador.eot_id], dtype=np.uint16)
    cats = analisar_moe.categorias([texto], tokenizador, ids)
    obtido = [(tokenizador.decode([int(i)]), analisar_moe.CATEGORIAS[c] if c >= 0 else "eot")
              for i, c in zip(ids, cats)]
    assert obtido == [("Segundo", "outros"), (" (", "citação"), ("SILVA", "citação"), (",", "citação"),
                      (" 2010", "citação"),  # um número dentro da citação: a citação vem primeiro
                      (")", "citação"), (" o", "palavra funcional"), (" desenvolvimento", "outros"),
                      (" de", "palavra funcional"), (" 12", "número"), (" casos", "outros"), (".", "pontuação"),
                      ("<|endoftext|>", "eot")]


@pytest.mark.parametrize("texto, casa", [
    ("(SILVA, 2010)", True), ("(SILVA; SOUZA, 2010)", True), ("(SILVA et al., 2010)", True),
    ("(SILVA, 2010, p. 12)", True), ("(SILVA, 2010; SOUZA, 2012a)", True), ("(SANTOS FILHO, 2019)", True),
    ("(Silva, 2010)", False),  # o sobrenome fora das maiúsculas da ABNT
    ("(ver Figura 2)", False), ("(2010)", False),
])
def test_regex_das_citacoes(texto, casa):
    assert bool(analisar_moe.REGEX_CITACAO.fullmatch(texto)) == casa


def test_palavra_funcional_so_como_palavra_inteira():
    # "de" sozinho é preposição; o mesmo texto colado numa palavra (como em "desde") não é
    assert analisar_moe.categoria("o de x", 1, 4, []) == analisar_moe.CATEGORIAS.index("palavra funcional")
    assert analisar_moe.categoria("desde", 0, 2, []) == analisar_moe.CATEGORIAS.index("outros")


def test_mapa_posicao_documento_pelo_cumsum_exclusivo_dos_eot():
    eot = 9
    ids = np.array([5, 6, eot, 7, eot, 8, 8, eot])
    # O eot fica no documento que ele fecha
    assert analisar_moe.documento_de_cada_posicao(ids, eot).tolist() == [0, 0, 0, 1, 1, 2, 2, 2]


def test_dump_e_analisar_num_modelo_minusculo(treino_moe_completo, corpus_mini, tokenizador, tmp_path):
    run = shutil.copytree(treino_moe_completo, tmp_path / "run")  # sem mexer na saída da fixture
    comum = ["--data-dir", str(corpus_mini), "--cache-dir", str(corpus_mini / "cache")]
    analisar_moe.main(["dump", "--ckpt", str(run / "final.pt"), "--out", str(run), *comum])
    ids = pre_tokenizar(str(corpus_mini / "val.txt"), tokenizador, str(corpus_mini / "cache"))
    n = len(GPTDatasetTokens(ids, 32, 32)) * 32  # posições de entrada das janelas da validação
    roteamento = np.load(run / "roteamento_val.npz")
    assert roteamento["topk"].shape == (2, n, 2) and roteamento["topk"].dtype == np.uint8  # (camadas, N, k)
    assert roteamento["peso_1a"].shape == (2, n) and roteamento["peso_1a"].dtype == np.float16

    analisar_moe.main(["analisar", "--run", str(run), *comum])
    with open(run / "analise" / "analise.json", encoding="utf-8") as f:
        r = json.load(f)
    assert r["conferencia"]["confere"]  # o npz bate com a carga do val na última linha do moe.csv
    # O mapa posição -> documento confere com a contagem de eot: 2 documentos, e os eot saem das posições
    doc = analisar_moe.documento_de_cada_posicao(ids, tokenizador.eot_id)
    assert (ids == tokenizador.eot_id).sum() == doc[-1] + 1 == r["documentos"] == 2
    assert r["posicoes"] == n and r["posicoes_sem_eot"] == n - (ids[:n] == tokenizador.eot_id).sum()
    assert set(r["especializacao_area"]) == {"centro", "área do centro", "macroárea do curso"}
    for nome in ("analise.md", "utilizacao.png"):
        assert (run / "analise" / nome).stat().st_size > 0
