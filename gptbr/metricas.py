"""Métricas de validação: loss média por token, perplexidade e bits por byte (BPB)."""
import math

import torch
from tokenizers.pre_tokenizers import ByteLevel


def tabela_bytes_por_token(tokenizador):
    """Número exato de bytes UTF-8 de cada token do vocabulário (problema 3 do notebook)."""
    alfabeto = set(ByteLevel.alphabet())
    bytes_por_token = torch.zeros(tokenizador.n_vocab, dtype=torch.long)
    for s, i in tokenizador.tok.get_vocab().items():
        if i != tokenizador.eot_id:  # o <|endoftext|> é o único token especial do tokenizador
            assert set(s) <= alfabeto, f"token {i} tem caractere fora do alfabeto byte-level"
        # BPE byte-level: cada byte do texto vira exatamente um caractere do vocabulário
        bytes_por_token[i] = len(s)
    bytes_por_token[tokenizador.eot_id] = 1  # convenção do professor (eee1996d): o separador conta como uma quebra de linha
    return bytes_por_token


def tabela_bytes_por_decode(tokenizador):
    """Método antigo do notebook (eee1996d), só para comparação: UTF-8 incompleto vira U+FFFD (3 bytes)."""
    bytes_por_token = torch.tensor([len(tokenizador.decode([i]).encode("utf-8")) for i in range(tokenizador.n_vocab)])
    bytes_por_token[tokenizador.eot_id] = 1
    return bytes_por_token


@torch.no_grad()
def avaliar(model, loader, bytes_por_token):
    """Loss média por token, perplexidade e BPB sobre o loader inteiro (problema 4 do notebook)."""
    estava_treinando = model.training
    model.eval()
    dispositivo = next(model.parameters()).device
    soma_loss, n_tokens, n_bytes = 0.0, 0, 0
    for input_batch, target_batch in loader:
        logits = model(input_batch.to(dispositivo))
        # Soma, e não média por lote: o último lote, menor, pesa só pelos tokens que tem
        soma_loss += torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), target_batch.to(dispositivo).flatten(), reduction="sum").item()
        n_tokens += target_batch.numel()
        n_bytes += bytes_por_token[target_batch].sum().item()
    model.train(estava_treinando)
    loss = soma_loss / n_tokens
    return {"loss": loss, "ppl": math.exp(loss), "bpb": soma_loss / (math.log(2) * n_bytes),
            "tokens": n_tokens, "bytes": n_bytes}
