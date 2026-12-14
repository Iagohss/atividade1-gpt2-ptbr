import os

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from gptbr.dados import GPTDatasetTokens, TokenizadorUFCG, criar_loader_treino, permutacao, pre_tokenizar


class GPTDatasetV1(Dataset):
    """Cópia do GPTDatasetV1 do livro (cap. 2), usada só para conferência num trecho pequeno."""
    # Copiada da célula 6c7f593b do notebook do professor (atividade1_inicio.ipynb)
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids, self.target_ids = [], []
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        for i in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i:i + max_length]))
            self.target_ids.append(torch.tensor(token_ids[i + 1:i + max_length + 1]))
    def __len__(self):
        return len(self.input_ids)
    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


@pytest.mark.parametrize("max_length, stride", [(64, 32), (64, 64)])
def test_janelas_iguais_as_do_livro(texto_val, tokenizador, max_length, stride):
    trecho = texto_val[:20_000]  # inclui separadores <|endoftext|>
    ds_livro = GPTDatasetV1(trecho, tokenizador, max_length, stride)
    ds_nosso = GPTDatasetTokens(np.asarray(tokenizador.encode(trecho), dtype=np.uint16), max_length, stride)
    assert len(ds_livro) == len(ds_nosso) > 0
    for k in range(len(ds_livro)):
        assert torch.equal(ds_livro[k][0], ds_nosso[k][0]) and torch.equal(ds_livro[k][1], ds_nosso[k][1])


def test_permutacao_depende_so_da_semente():
    a = permutacao(1000, 123)
    torch.manual_seed(0)
    torch.rand(10)  # mexe no RNG global
    assert torch.equal(permutacao(1000, 123), a)
    assert not torch.equal(permutacao(1000, 124), a)


def test_pular_k_lotes_devolve_exatamente_a_cauda(ids_val):
    ds = GPTDatasetTokens(ids_val[:20_000], 32, 32)
    perm = permutacao(len(ds), 123)
    todos = list(criar_loader_treino(ds, perm, 8, pular=0))
    cauda = list(criar_loader_treino(ds, perm, 8, pular=5))
    assert len(todos) == len(ds) // 8 and len(cauda) == len(todos) - 5
    for (x1, y1), (x2, y2) in zip(todos[5:], cauda):
        assert torch.equal(x1, x2) and torch.equal(y1, y2)


def test_nome_do_cache_muda_com_o_tokenizador_e_com_o_texto(tmp_path, tokenizador, caminho_tokenizador):
    cache = tmp_path / "cache"
    texto = tmp_path / "mini.txt"
    texto.write_text("Primeiro documento.\n<|endoftext|>\nSegundo documento.\n<|endoftext|>\n", encoding="utf-8")
    pre_tokenizar(str(texto), tokenizador, str(cache))
    pre_tokenizar(str(texto), tokenizador, str(cache))  # mesmo par: lê o cache, não cria outro arquivo
    assert len(os.listdir(cache)) == 1

    outro_json = tmp_path / "tokenizer.json"  # mesmo vocabulário, mas outro arquivo (e outro SHA-256)
    outro_json.write_text(open(caminho_tokenizador, encoding="utf-8").read() + "\n", encoding="utf-8")
    pre_tokenizar(str(texto), TokenizadorUFCG(str(outro_json)), str(cache))
    texto.write_text("Outro texto.\n<|endoftext|>\n", encoding="utf-8")
    pre_tokenizar(str(texto), tokenizador, str(cache))

    nomes = sorted(os.listdir(cache))
    assert len(nomes) == 3 and all(n.startswith("mini_") and n.endswith(".npy") for n in nomes)  # nenhum .tmp
