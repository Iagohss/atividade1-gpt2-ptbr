import math

import numpy as np
import torch

from gptbr.dados import SEP, GPTDatasetTokens, criar_loader_val
from gptbr.metricas import avaliar, tabela_bytes_por_decode, tabela_bytes_por_token
from gptbr.modelo import GPTModel


def test_bytes_exatos_somam_o_tamanho_de_cada_documento(texto_val, tokenizador):
    tabela = tabela_bytes_por_token(tokenizador)
    docs = [d for d in texto_val.split(SEP) if d.strip()]
    assert len(docs) == 1152
    for doc, ids in zip(docs, tokenizador.encode_batch(docs)):
        assert tabela[ids].sum().item() == len(doc.encode("utf-8"))


def test_metodo_antigo_difere_em_139_tokens(tokenizador):
    difere = tabela_bytes_por_token(tokenizador) != tabela_bytes_por_decode(tokenizador)
    assert difere.sum().item() == 139


def test_vies_do_metodo_antigo_na_validacao(ids_val, tokenizador):
    # Alvos das 6.156 janelas de validação com contexto 256, em ordem: ids[1], ..., ids[6156·256]
    n_janelas = len(GPTDatasetTokens(ids_val, 256, 256))
    alvos = torch.from_numpy(ids_val[1:1 + n_janelas * 256].astype(np.int64))
    exatos = tabela_bytes_por_token(tokenizador)[alvos]
    antigos = tabela_bytes_por_decode(tokenizador)[alvos]
    assert n_janelas == 6156
    assert (exatos.sum().item(), antigos.sum().item()) == (7_882_503, 7_884_234)
    assert (exatos != antigos).sum().item() == 905
    # BPB = soma das losses / (ln 2 · bytes): o denominador inflado subestima o BPB em 0,022%
    assert round((exatos.sum().item() / antigos.sum().item() - 1) * 100, 3) == -0.022


def test_avaliar_pondera_por_token(ids_val, tokenizador):
    torch.manual_seed(123)
    model = GPTModel({"vocab_size": 16000, "context_length": 32, "emb_dim": 32, "n_heads": 2,
                      "n_layers": 2, "drop_rate": 0.1, "qkv_bias": False})
    ds = GPTDatasetTokens(ids_val[:10 * 32 + 1], 32, 32)
    assert len(ds) == 10
    tabela = tabela_bytes_por_token(tokenizador)
    em_lotes = avaliar(model, criar_loader_val(ds, 4), tabela)  # lotes de 4, 4 e 2 janelas
    de_uma_vez = avaliar(model, criar_loader_val(ds, 10), tabela)  # um lote só
    assert model.training  # avaliar restaura o modo anterior
    assert em_lotes["tokens"] == de_uma_vez["tokens"] == 320
    assert math.isclose(em_lotes["loss"], de_uma_vez["loss"], rel_tol=1e-6)
    assert math.isclose(em_lotes["bpb"], de_uma_vez["bpb"], rel_tol=1e-6)
    # A média das médias por lote (calc_loss_loader do livro) dá ao lote de 2 janelas o peso de 1/3, e não 2/10
    model.eval()
    with torch.no_grad():
        medias = [torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
                  for x, y in criar_loader_val(ds, 4)]
    assert not math.isclose(sum(medias) / len(medias), de_uma_vez["loss"], rel_tol=1e-4)
