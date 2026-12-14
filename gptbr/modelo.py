# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch
#
# Cópia de rasbt/LLMs-from-scratch (commit a661ecd, versão 1.0.20 do pacote), licença Apache-2.0
# (texto em LICENSE-LLMs-from-scratch.txt), sem mudança de comportamento, nomes ou comentários:
#   - MultiHeadAttention: pkg/llms_from_scratch/ch03.py, linhas 98-151
#   - LayerNorm, GELU, FeedForward, TransformerBlock e GPTModel: pkg/llms_from_scratch/ch04.py, linhas 11-104
#   - generate_text_simple: pkg/llms_from_scratch/ch04.py, linhas 107-130
# Modificações deste arquivo: junta os dois trechos e acrescenta, no fim, MultiHeadAttentionSDPA,
# construir_modelo e contar_parametros (código novo da Atividade 1).

import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by n_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads  # Reduce the projection dim to match desired output dim

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)  # Shape: (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head

        # Original mask truncated to the number of tokens and converted to boolean
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.reshape(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)  # optional projection

        return context_vec


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_resid = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)   # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_resid(x)
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed-forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_resid(x)
        x = x + shortcut  # Add the original input back

        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


def generate_text_simple(model, idx, max_new_tokens, context_size):
    # idx is (B, T) array of indices in the current context
    for _ in range(max_new_tokens):

        # Crop current context if it exceeds the supported context size
        # E.g., if LLM supports only 5 tokens, and the context size is 10
        # then only the last 5 tokens are used as context
        idx_cond = idx[:, -context_size:]

        # Get the predictions
        with torch.no_grad():
            logits = model(idx_cond)

        # Focus only on the last time step
        # (batch, n_token, vocab_size) becomes (batch, vocab_size)
        logits = logits[:, -1, :]

        # Get the idx of the vocab entry with the highest logits value
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)

        # Append sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)  # (batch, n_tokens+1)

    return idx


######################
# Código novo (Atividade 1)
######################


class MultiHeadAttentionSDPA(nn.Module):
    """MultiHeadAttention do livro com só o núcleo trocado por scaled_dot_product_attention (SDPA).

    Mesmas projeções W_query, W_key, W_value e out_proj, sem o buffer mask: is_causal=True aplica a
    máscara causal dentro do kernel. Na T4 (sm75) o SDPA não tem o backend Flash (o FlashAttention-2
    exige sm80+) e usa o memory-efficient, que também faz o dropout.
    """
    def __init__(self, d_in, d_out, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by n_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout_p = dropout  # float, e não nn.Dropout: o dropout dos pesos de atenção roda dentro do SDPA

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Como no livro: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        # O núcleo do livro (scores, máscara, softmax de scores/√head_dim, dropout e produto por V) num kernel só.
        # O SDPA aplica o dropout que receber mesmo em eval, por isso dropout_p = 0 fora do treino.
        context_vec = torch.nn.functional.scaled_dot_product_attention(
            queries, keys, values, is_causal=True, dropout_p=self.dropout_p if self.training else 0.0)

        # Como no livro: (b, num_heads, num_tokens, head_dim) -> (b, num_tokens, d_out) -> out_proj
        context_vec = context_vec.transpose(1, 2).reshape(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)

        return context_vec


def construir_modelo(cfg):
    """GPT-2 do livro com a seção [modelo] da config; com atencao = "sdpa", troca a atenção de cada bloco."""
    m = cfg["modelo"]
    assert m["atencao"] in ("livro", "sdpa"), f"atencao desconhecida: {m['atencao']!r}"
    model = GPTModel(m)  # sempre o modelo do livro: mesma inicialização e mesmo consumo do RNG nas duas atenções
    if m["atencao"] == "sdpa":
        for bloco in model.trf_blocks:
            with torch.random.fork_rng(devices=[]):  # a troca não consome o RNG global da CPU
                sdpa = MultiHeadAttentionSDPA(d_in=m["emb_dim"], d_out=m["emb_dim"], dropout=m["drop_rate"],
                                              num_heads=m["n_heads"], qkv_bias=m["qkv_bias"])
            # Os pesos iniciais vêm da atenção do livro; strict: uma chave faltando ou sobrando dá erro
            sdpa.load_state_dict({k: v for k, v in bloco.att.state_dict().items() if k != "mask"}, strict=True)
            bloco.att = sdpa
    return model


def contar_parametros(model):
    """Parâmetros totais e ativos por token, com e sem embeddings e cabeça de saída."""
    totais = sum(p.numel() for p in model.parameters())
    sem_embeddings = totais - model.tok_emb.weight.numel() - model.pos_emb.weight.numel()
    return {
        "totais": totais,
        # Denso: nenhuma camada é roteada; por convenção (a mesma dos MoE), as tabelas de embedding contam inteiras
        "ativos_por_token": totais,
        # a cabeça de saída conta: sem weight tying, ela não repete os pesos do tok_emb
        "sem_embeddings": sem_embeddings,
        "sem_embeddings_e_cabeca": sem_embeddings - model.out_head.weight.numel(),
    }
