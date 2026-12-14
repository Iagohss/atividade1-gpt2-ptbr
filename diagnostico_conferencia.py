"""Diagnóstico da conferência compile × eager dos MoE: gera runs/conferencia_etapa2_diagnostico.txt (Limitações do artigo).

Uso: python diagnostico_conferencia.py <cuda|cpu> <saída.txt> <corpus> <cache> <config> [<config> ...]

Para cada config (nome em configs/, sem .toml), no 1º lote do treino e com o modelo recém-inicializado em eval, calcula
o gradiente de cada tensor em fp32 puro, em eager fp16 e compilado em fp16, e grava os maiores erros relativos entre os
três. Rodado na T4 em 2026-12-14 com as configs vanilla, moe_ativos e moe_totais, numa célula à parte do notebook.
"""
import sys, tomllib, torch
from gptbr.dados import GPTDatasetTokens, TokenizadorUFCG, criar_loader_treino, permutacao, pre_tokenizar
from gptbr.modelo import construir_modelo
from train import calc_loss_batch, criar_calc_loss

dispositivo, saida, corpus, cache, *configs = sys.argv[1:]
ids = pre_tokenizar(f"{corpus}/train.txt", TokenizadorUFCG(f"{corpus}/tokenizer_16k/tokenizer.json"), cache)


def grads(model, funcao, x, y, amp):
    # fp16 com a loss multiplicada por 65536 (como o GradScaler) ou fp32 puro; gradientes devolvidos sem a escala
    model.zero_grad(set_to_none=True)
    escala = 65536.0 if amp else 1.0
    with torch.autocast(dispositivo, dtype=torch.float16, enabled=amp):
        loss, _ = funcao(x, y, model)
    (loss * escala).backward()
    return {n: torch.zeros_like(p) if p.grad is None else p.grad.float() / escala for n, p in model.named_parameters()}


def rel(a, b):
    return ((a - b).norm() / b.norm()).item() if b.norm() > 0 else float("nan")


linhas = []
for nome in configs:
    with open(f"configs/{nome}.toml", "rb") as f:
        cfg = tomllib.load(f)
    contexto = cfg["modelo"]["context_length"]
    ds = GPTDatasetTokens(ids, contexto, contexto)
    x, y = next(iter(criar_loader_treino(ds, permutacao(len(ds), cfg["seed"]), cfg["treino"]["batch_size"], pular=0)))
    x, y = x.to(dispositivo), y.to(dispositivo)
    torch.manual_seed(cfg["seed"])
    model = construir_modelo(cfg).to(dispositivo).eval()
    torch._dynamo.reset()
    g32 = grads(model, calc_loss_batch, x, y, amp=False)
    ge = grads(model, calc_loss_batch, x, y, amp=True)
    gc = grads(model, criar_calc_loss(True), x, y, amp=True)
    erros = sorted(((rel(gc[n], ge[n]), rel(ge[n], g32[n]), rel(gc[n], g32[n]), n) for n in g32), reverse=True)
    linhas.append(f"== {nome}: pior comp x eager {erros[0][0]:.2e} | pior eager x fp32 {max(e[1] for e in erros):.2e}"
                  f" | pior comp x fp32 {max(e[2] for e in erros):.2e}")
    linhas += [f"   {n}: comp x eager {ce:.2e} | eager x fp32 {e32:.2e} | comp x fp32 {c32:.2e}"
               for ce, e32, c32, n in erros[:6]]
    del model
with open(saida, "w", encoding="utf-8") as f:
    f.write("\n".join(linhas) + "\n")
print("\n".join(linhas))
