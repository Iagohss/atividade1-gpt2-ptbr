"""Fixtures dos testes. Rode da raiz do repositório: python -m pytest

O corpus vem de CORPUS_DIR (padrão: ../corpus/corpus_ufcg_introducoes_alunos, relativo à raiz).
Os testes gravam só em diretórios temporários do pytest, nunca em runs/.
"""
import os
import shutil
import tomllib

# Os testes rodam em CPU também no Colab: esconde a GPU antes de o torch inicializar o CUDA
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pandas as pd
import pytest

import train
from gptbr.dados import SEP, TokenizadorUFCG, tokenizar_documentos

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_CPU = os.path.join(RAIZ, "configs", "teste_cpu.toml")
CONFIG_CPU_MOE = os.path.join(RAIZ, "configs", "teste_cpu_moe.toml")


@pytest.fixture(scope="session")
def cfg_base():
    with open(os.path.join(RAIZ, "configs", "vanilla.toml"), "rb") as f:
        return tomllib.load(f)


@pytest.fixture(scope="session")
def config_cpu():
    return CONFIG_CPU


@pytest.fixture(scope="session")
def config_cpu_moe():
    return CONFIG_CPU_MOE


@pytest.fixture(scope="session")
def corpus_dir():
    caminho = os.path.abspath(os.path.join(RAIZ, os.environ.get("CORPUS_DIR", "../corpus/corpus_ufcg_introducoes_alunos")))
    if not os.path.exists(os.path.join(caminho, "val.txt")):
        pytest.fail(f"Corpus não encontrado em {caminho}: defina CORPUS_DIR com a pasta que tem "
                    "train.txt, val.txt e tokenizer_16k/.")
    return caminho


@pytest.fixture(scope="session")
def caminho_tokenizador(corpus_dir):
    return os.path.join(corpus_dir, "tokenizer_16k", "tokenizer.json")


@pytest.fixture(scope="session")
def tokenizador(caminho_tokenizador):
    return TokenizadorUFCG(caminho_tokenizador)


@pytest.fixture(scope="session")
def texto_val(corpus_dir):
    with open(os.path.join(corpus_dir, "val.txt"), encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="session")
def ids_val(texto_val, tokenizador):
    return tokenizar_documentos(texto_val, tokenizador)


@pytest.fixture(scope="session")
def corpus_mini(tmp_path_factory, corpus_dir, caminho_tokenizador):
    """Os 3 primeiros documentos do treino e os 2 primeiros da validação, no formato original, e o val.parquet
    dos mesmos 2 documentos (para o analisar_moe.py)."""
    destino = tmp_path_factory.mktemp("corpus_mini")
    os.makedirs(destino / "tokenizer_16k")
    shutil.copy(caminho_tokenizador, destino / "tokenizer_16k")
    for nome, n_docs in [("train", 3), ("val", 2)]:
        with open(os.path.join(corpus_dir, f"{nome}.txt"), encoding="utf-8") as f:
            docs = [d for d in f.read().split(SEP) if d.strip()][:n_docs]
        (destino / f"{nome}.txt").write_text("".join(d + SEP for d in docs), encoding="utf-8")
    pd.read_parquet(os.path.join(corpus_dir, "val.parquet")).iloc[:2].to_parquet(destino / "val.parquet")
    return destino


@pytest.fixture(scope="session")
def treinar(corpus_mini):
    """Roda o train.py no mesmo processo, com o corpus mínimo e a config de teste em CPU."""
    def _treinar(saida, *extras, config=CONFIG_CPU):
        train.main(["--config", str(config), "--data-dir", str(corpus_mini),
                    "--cache-dir", str(corpus_mini / "cache"), "--out", str(saida), *extras])
    return _treinar


@pytest.fixture(scope="session")
def treino_interrompido(tmp_path_factory, treinar):
    """Saída de um treino que caiu no passo 6, com o checkpoint do passo 4."""
    saida = tmp_path_factory.mktemp("interrompido") / "saida"
    treinar(saida, "--max-steps", "6")
    return saida


@pytest.fixture(scope="session")
def treino_completo(tmp_path_factory, treinar):
    saida = tmp_path_factory.mktemp("completo") / "saida"
    treinar(saida)
    return saida


@pytest.fixture(scope="session")
def treino_moe_completo(tmp_path_factory, treinar):
    """Treino completo do MoE minúsculo (teste_cpu_moe.toml) no corpus mínimo."""
    saida = tmp_path_factory.mktemp("moe_completo") / "saida"
    treinar(saida, config=CONFIG_CPU_MOE)
    return saida
