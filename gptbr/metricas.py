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
    """Loss média por token, perplexidade e BPB sobre o loader inteiro (problema 4 do notebook).

    A loss é só a cross-entropy: a auxiliar do MoE não entra. Num MoE, devolve também, em roteamento, as estatísticas
    de cada camada no loader inteiro: contagens da 1ª escolha (conta_1a) e das k escolhas (carga), entropia média do
    roteador por token e peso médio da 1ª escolha. No vanilla, roteamento é None.
    """
    estava_treinando = model.training
    model.eval()
    dispositivo = next(model.parameters()).device
    moes = [m for m in model.modules() if hasattr(m, "carga")]  # as camadas MoE; vazio no vanilla
    soma_loss, n_tokens, n_bytes, somas_moe = 0.0, 0, 0, 0
    for input_batch, target_batch in loader:
        logits = model(input_batch.to(dispositivo))
        # Soma, e não média por lote: o último lote, menor, pesa só pelos tokens que tem
        soma_loss += torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), target_batch.to(dispositivo).flatten(), reduction="sum").item()
        n_tokens += target_batch.numel()
        n_bytes += bytes_por_token[target_batch].sum().item()
        if moes:  # as somas do lote que cada camada guardou no forward, acumuladas no device: (camadas, 2E + 2)
            somas_moe = somas_moe + torch.stack([torch.cat([m.conta_1a, m.carga, m.soma_entropia.view(1),
                                                            m.soma_peso_1a.view(1)]) for m in moes]).double()
    model.train(estava_treinando)
    loss = soma_loss / n_tokens
    roteamento = None
    if moes:
        E = moes[0].E
        linhas = somas_moe.tolist()  # um único .tolist(): uma sincronização para todas as camadas
        roteamento = {"conta_1a": [linha[:E] for linha in linhas], "carga": [linha[E:2 * E] for linha in linhas],
                      "entropia_roteador": [linha[2 * E] / n_tokens for linha in linhas],
                      "peso_1a": [linha[2 * E + 1] / n_tokens for linha in linhas]}
    return {"loss": loss, "ppl": math.exp(loss), "bpb": soma_loss / (math.log(2) * n_bytes),
            "tokens": n_tokens, "bytes": n_bytes, "roteamento": roteamento}
