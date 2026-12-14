"""Registro do ambiente de cada execução: versões, GPU e a impressão digital do código."""
import hashlib
import os
import platform

import tokenizers
import torch

from gptbr.dados import sha256_arquivo

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def impressao_digital():
    """SHA-256 do código que produz os números: os scripts da raiz e gptbr/*.py (configs e notebook ficam fora).

    É o mesmo valor de:
    cd <raiz> && LC_ALL=C sha256sum analisar_moe.py benchmark.py comparar.py evaluate.py gptbr/*.py train.py | sha256sum
    """
    nomes = sorted(["analisar_moe.py", "benchmark.py", "comparar.py", "evaluate.py", "train.py"]
                   + [f"gptbr/{n}" for n in os.listdir(os.path.join(RAIZ, "gptbr")) if n.endswith(".py")])
    linhas = "".join(f"{sha256_arquivo(os.path.join(RAIZ, nome))}  {nome}\n" for nome in nomes)  # a saída do sha256sum
    return hashlib.sha256(linhas.encode()).hexdigest()


def registro_ambiente():
    """Versões, GPU e impressão digital do código: vão para o ambiente.jsonl do treino e para o benchmark.csv."""
    cuda = torch.cuda.is_available()
    try:
        import triton  # vem com o torch para CUDA (o torch.compile gera kernels Triton); o torch de CPU não o traz
        versao_triton = triton.__version__
    except ImportError:
        versao_triton = None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": versao_triton,
        "tokenizers": tokenizers.__version__,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "capability": list(torch.cuda.get_device_capability(0)) if cuda else None,
        "threads": torch.get_num_threads(),
        "impressao_digital": impressao_digital(),
    }
