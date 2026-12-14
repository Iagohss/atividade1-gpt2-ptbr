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
# MoEFeedForward, construir_modelo e contar_parametros (código novo da Atividade 1).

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


class MoEFeedForward(nn.Module):
    """Mixture of Experts no lugar do FeedForward do livro: E especialistas e um roteador top-k.

    Cada especialista é igual ao FeedForward do livro (Linear com bias, GELU do livro, Linear com bias), só com a
    dimensão oculta hidden_especialista, para isolar o efeito do MoE. O roteador é um Linear sem bias calculado em
    fp32 (a "selective precision" do Switch Transformer); a softmax é completa sobre os E logits, e os k pesos
    escolhidos são renormalizados para somar 1 (GShard, Mixtral). Despacho denso: os E especialistas calculam todos
    os T tokens, e a saída junta só as k saídas escolhidas de cada token, por gather. Sem capacidade (nenhum token é
    descartado) e sem ruído no roteador: o forward não consome o RNG.
    """
    def __init__(self, emb_dim, cfg_moe):
        super().__init__()
        self.E = cfg_moe["n_especialistas"]
        self.k = cfg_moe["top_k"]
        self.alpha_aux = cfg_moe["alpha_aux"]  # peso da loss auxiliar de cada camada, aplicado na calc_loss_batch
        h = cfg_moe["hidden_especialista"]
        self.roteador = nn.Linear(emb_dim, self.E, bias=False)
        # ModuleList, e não os pesos empilhados num tensor (E, d, h): empilhados, os biases teriam 2 dimensões e
        # cairiam no weight decay
        self.especialistas = nn.ModuleList(
            nn.Sequential(nn.Linear(emb_dim, h), GELU(), nn.Linear(h, emb_dim)) for _ in range(self.E))
        # Guardados pelo forward. aux: a loss auxiliar do passo, lida pela calc_loss_batch. Os outros, sem gradiente,
        # são somas do lote lidas pelo treino (moe.csv) e pelo avaliar. Começam em None porque o avaliar acha as
        # camadas MoE pelo atributo carga, e no evaluate.py o 1º forward é o do próprio avaliar
        self.aux = None
        self.conta_1a = None  # tokens cuja 1ª escolha é cada especialista (o numerador de f)
        self.carga = None  # escolhas de cada especialista, contando as k
        self.soma_entropia = None  # soma, nos tokens, da entropia da distribuição do roteador
        self.soma_peso_1a = None  # soma, nos tokens, do peso renormalizado da 1ª escolha

    def rotear(self, x):
        """Logits, probabilidades, pesos renormalizados e índices top-k do roteador para x de forma (T, d)."""
        # x.device.type, e não "cpu" fixo: na T4 o autocast ligado é o "cuda", e o roteador sairia em fp16
        with torch.autocast(x.device.type, enabled=False):
            logits = self.roteador(x.float())  # (T, E) em fp32
            probs = torch.softmax(logits, dim=-1)  # sobre os E especialistas: o P_i da loss auxiliar usa todos
        pesos, idx = probs.topk(self.k, dim=-1)  # (T, k), em ordem decrescente: idx[:, 0] é a 1ª escolha
        return logits, probs, pesos / pesos.sum(dim=-1, keepdim=True), idx  # os k pesos de cada token somam 1

    def forward(self, x):
        b, num_tokens, d = x.shape
        x = x.reshape(-1, d)  # (T, d): uma linha por token, T = b · num_tokens
        logits, probs, pesos, idx = self.rotear(x)
        # Despacho denso: os E especialistas calculam todos os tokens, e o gather pega só as k saídas escolhidas.
        # Sem multiplicar as outras por peso zero: 0 × inf = NaN, e o overflow em fp16 de um especialista não
        # escolhido contaminaria a saída
        saidas = torch.stack([especialista(x) for especialista in self.especialistas], dim=1)  # (T, E, d)
        escolhidas = saidas.gather(1, idx.unsqueeze(-1).expand(-1, -1, d))  # (T, k, d)
        y = (pesos.unsqueeze(-1) * escolhidas).sum(dim=1)  # (T, d): as k saídas ponderadas pelos pesos

        # Loss auxiliar de balanceamento do Switch (Eq. 4), sem o α: aux = E · Σ_i f_i · P_i, que vale 1 com carga e
        # roteador balanceados. f_i é a fração dos tokens cuja 1ª escolha é i (o c_e do GShard), sem gradiente; P_i é
        # a probabilidade média que o roteador dá a i, e é por ela que o gradiente da aux chega ao roteador
        conta_1a = torch.nn.functional.one_hot(idx[:, 0], num_classes=self.E).sum(dim=0)  # num_classes: forma fixa
        self.aux = self.E * (conta_1a / x.shape[0] * probs.mean(dim=0)).sum()
        with torch.no_grad():  # estatísticas do lote: fora do grafo do backward
            self.conta_1a = conta_1a
            self.carga = torch.nn.functional.one_hot(idx, num_classes=self.E).sum(dim=(0, 1))
            # Com log_softmax, e não probs.log(): uma probabilidade que vira 0 em fp32 daria 0 × (−inf) = NaN
            self.soma_entropia = -(probs * torch.log_softmax(logits, dim=-1)).sum()
            self.soma_peso_1a = pesos[:, 0].sum()
        return y.reshape(b, num_tokens, d)


def construir_modelo(cfg):
    """GPT-2 do livro com a seção [modelo] da config.

    Com atencao = "sdpa", troca a atenção de cada bloco; com a tabela [modelo.moe], troca o FeedForward de cada bloco
    por uma MoEFeedForward.
    """
    m = cfg["modelo"]
    assert m["atencao"] in ("livro", "sdpa"), f"atencao desconhecida: {m['atencao']!r}"
    model = GPTModel(m)  # sempre o modelo do livro: mesma inicialização e mesmo consumo do RNG em todas as variantes
    if m["atencao"] == "sdpa":
        for bloco in model.trf_blocks:
            with torch.random.fork_rng(devices=[]):  # a troca não consome o RNG global da CPU
                sdpa = MultiHeadAttentionSDPA(d_in=m["emb_dim"], d_out=m["emb_dim"], dropout=m["drop_rate"],
                                              num_heads=m["n_heads"], qkv_bias=m["qkv_bias"])
            # Os pesos iniciais vêm da atenção do livro; strict: uma chave faltando ou sobrando dá erro
            sdpa.load_state_dict({k: v for k, v in bloco.att.state_dict().items() if k != "mask"}, strict=True)
            bloco.att = sdpa
    if "moe" in m:
        # Um fork só: cada camada sorteia pesos próprios, e o RNG global volta ao estado do vanilla. Embeddings,
        # atenção e cabeça ficam com os pesos iniciais do vanilla da mesma seed. As máscaras de dropout seguem a mesma
        # sequência do vanilla só quando valem quatro condições: o mesmo estado inicial do RNG (este fork), o mesmo
        # modo de execução (eager com eager, compile com compile), nenhuma operação aleatória no MoE e os mesmos
        # dropouts na mesma ordem. Conferido em CPU (tests/test_moe.py), mas não na T4
        with torch.random.fork_rng(devices=[]):
            for bloco in model.trf_blocks:
                bloco.ff = MoEFeedForward(m["emb_dim"], m["moe"])
    return model


def contar_parametros(model):
    """Parâmetros totais e ativos por token (com e sem embeddings e cabeça, e só do FFN) e FLOPs por token do forward.

    Num MoE, cada token passa por k dos E especialistas de cada camada: os outros E − k não contam como ativos. Os
    FLOPs seguem a convenção da Etapa 1: 2 por peso das matmuls (sem tok_emb e pos_emb, que são consultas a tabelas,
    e com a cabeça de saída) mais 4 · n_layers · n_ctx · d de QKᵀ e AV com o contexto cheio.
    """
    totais = sum(p.numel() for p in model.parameters())
    sem_embeddings = totais - model.tok_emb.weight.numel() - model.pos_emb.weight.numel()
    moes = [m for m in model.modules() if isinstance(m, MoEFeedForward)]
    # Por camada MoE, os E − k especialistas que o token não usa (todos do mesmo tamanho que o primeiro)
    inativos = sum((m.E - m.k) * sum(p.numel() for p in m.especialistas[0].parameters()) for m in moes)
    pesos_inativos = sum((m.E - m.k) * sum(c.weight.numel() for c in m.especialistas[0] if isinstance(c, nn.Linear))
                         for m in moes)
    ffn = sum(p.numel() for bloco in model.trf_blocks for p in bloco.ff.parameters())
    pesos_matmul = sum(c.weight.numel() for c in model.modules() if isinstance(c, nn.Linear))
    n_ctx, d = model.pos_emb.weight.shape
    atencao = 4 * len(model.trf_blocks) * n_ctx * d  # QKᵀ e AV: 2 matmuls × 2 FLOPs × n_ctx × d por camada
    return {
        "totais": totais,
        # No denso, nada sai; por convenção (a mesma nos MoE), as tabelas de embedding contam inteiras
        "ativos_por_token": totais - inativos,
        # a cabeça de saída conta: sem weight tying, ela não repete os pesos do tok_emb
        "sem_embeddings": sem_embeddings,
        "sem_embeddings_e_cabeca": sem_embeddings - model.out_head.weight.numel(),
        "ffn_totais": ffn,  # no MoE, com o roteador
        "ffn_ativos": ffn - inativos,
        "flops_por_token_teoricos": 2 * (pesos_matmul - pesos_inativos) + atencao,  # só os k especialistas escolhidos
        "flops_por_token_executados": 2 * pesos_matmul + atencao,  # despacho denso: os E calculam todos os tokens
    }
