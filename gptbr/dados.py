"""Dados: tokenizador, pré-tokenização com cache, janelas do livro e loaders com ordem explícita.

TokenizadorUFCG, a pré-tokenização e GPTDatasetTokens vêm do notebook do professor
(atividade1_inicio.ipynb, células 3ff2e2a2, 27d7fdc6 e 6c7f593b). Mudanças: o tokenizador guarda
o SHA-256 do tokenizer.json, o cache tem nome por hash e é gravado de forma atômica, e os
loaders seguem uma permutação explícita (o problema 2 do notebook).
"""
import hashlib
import os

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset

SEP = "\n<|endoftext|>\n"   # separador de documentos nos arquivos .txt


def sha256_arquivo(caminho):
    """SHA-256 do arquivo (o mesmo valor que o sha256sum imprime)."""
    with open(caminho, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class TokenizadorUFCG:
    """Envolve o tokenizador da Hugging Face com a interface do tiktoken usada no livro."""
    def __init__(self, caminho):
        self.tok = Tokenizer.from_file(caminho)
        self.eot_id = self.tok.token_to_id("<|endoftext|>")
        self.n_vocab = self.tok.get_vocab_size()
        self.sha256 = sha256_arquivo(caminho)  # identifica o tokenizador no cache e nos checkpoints

    def encode(self, texto, allowed_special=None):
        # <|endoftext|> já é reconhecido como token especial pelo tokenizer.json
        return self.tok.encode(texto).ids

    def encode_batch(self, textos):
        return [e.ids for e in self.tok.encode_batch(textos)]

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)


def tokenizar_documentos(texto, tokenizador, tamanho_lote=1000):
    """Ids de todos os documentos do texto, cada um seguido de <|endoftext|>, em uint16."""
    docs = [d for d in texto.split(SEP) if d.strip()]
    pedacos = []
    for i in range(0, len(docs), tamanho_lote):
        for ids in tokenizador.encode_batch(docs[i:i + tamanho_lote]):
            pedacos.append(np.asarray(ids + [tokenizador.eot_id], dtype=np.uint16))
    return np.concatenate(pedacos)


def pre_tokenizar(caminho_txt, tokenizador, dir_cache):
    """tokenizar_documentos com cache em .npy; o nome do cache depende do tokenizador e do texto."""
    nome = os.path.splitext(os.path.basename(caminho_txt))[0]
    chave = f"tok{tokenizador.sha256[:12]}_txt{sha256_arquivo(caminho_txt)[:12]}"
    destino = os.path.join(dir_cache, f"{nome}_{chave}.npy")
    if os.path.exists(destino):
        return np.load(destino)
    with open(caminho_txt, encoding="utf-8") as f:
        tokens = tokenizar_documentos(f.read(), tokenizador)
    os.makedirs(dir_cache, exist_ok=True)
    with open(destino + ".tmp", "wb") as f:  # arquivo já aberto: np.save não acrescenta ".npy" ao nome
        np.save(f, tokens)
    os.replace(destino + ".tmp", destino)  # uma queda no meio da gravação nunca deixa um .npy truncado
    return tokens


class GPTDatasetTokens(Dataset):
    """Mesmas janelas do GPTDatasetV1, recortadas sob demanda de um array de ids pré-tokenizado."""
    def __init__(self, token_ids, max_length, stride):
        self.ids = torch.from_numpy(token_ids.astype(np.int64))
        self.max_length, self.stride = max_length, stride
        self.n = len(range(0, len(token_ids) - max_length, stride))
    def __len__(self):
        return self.n
    def __getitem__(self, idx):
        i = idx * self.stride
        x = self.ids[i:i + self.max_length]
        y = self.ids[i + 1:i + self.max_length + 1]
        return x, y


def permutacao(n_janelas, seed):
    """Ordem das janelas na época: depende só da semente, não do RNG global nem de iter()."""
    return torch.randperm(n_janelas, generator=torch.Generator().manual_seed(seed))


def criar_loader_treino(dataset, perm, batch_size, pular):
    """Lotes na ordem de perm, a partir do lote `pular` (= passos já concluídos)."""
    cuda = torch.cuda.is_available()
    # generator próprio: cada iter() sorteia _base_seed nele, e não no RNG global que alimenta o dropout
    return DataLoader(dataset, batch_size=batch_size, sampler=perm[pular * batch_size:].tolist(),
                      drop_last=True, num_workers=2 if cuda else 0, pin_memory=cuda,
                      generator=torch.Generator())


def criar_loader_val(dataset, batch_size):
    """Validação em ordem, com o último lote menor (drop_last=False)."""
    cuda = torch.cuda.is_available()
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False,
                      num_workers=2 if cuda else 0, pin_memory=cuda, generator=torch.Generator())
