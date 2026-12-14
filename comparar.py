"""Compara execuções do train.py: curvas de loss, LR e norma do gradiente, e uma tabela em markdown.

Uso: python comparar.py <pasta_run>... --saida <prefixo>

Lê o log.csv e o parametros.json de cada pasta, grava a figura em <prefixo>.png e imprime a tabela na saída
padrão. Um número que a pasta não tem (sem parametros.json, ou no formato anterior à Etapa 2, sem as contagens do
FFN e os FLOPs) sai como "—".
"""
import argparse
import csv
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")  # sem janela: só grava o arquivo
import matplotlib.pyplot as plt  # noqa: E402


def ler_log(pasta):
    """As linhas do log.csv da pasta, com os campos como float (campo vazio vira None)."""
    with open(os.path.join(pasta, "log.csv"), encoding="utf-8") as f:
        return [{coluna: float(valor) if valor else None for coluna, valor in linha.items()}
                for linha in csv.DictReader(f)]


def ler_parametros(pasta):
    """O parametros.json da pasta; sem ele, um dict vazio."""
    caminho = os.path.join(pasta, "parametros.json")
    if not os.path.exists(caminho):
        return {}
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def serie(linhas, coluna):
    """(tokens, valores) das linhas em que a coluna tem valor (a val_loss só existe nos 10 pontos)."""
    pares = [(linha["tokens"], linha[coluna]) for linha in linhas if linha[coluna] is not None]
    return [t for t, _ in pares], [v for _, v in pares]


def numero(x, formato):
    return "—" if x is None else format(x, formato)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compara os log.csv de execuções do train.py.")
    parser.add_argument("pastas", nargs="+", help="pastas de execução, cada uma com o seu log.csv")
    parser.add_argument("--saida", required=True, help="prefixo da figura (ex.: runs/varredura_lr/curvas)")
    args = parser.parse_args(argv)
    logs = {os.path.basename(os.path.normpath(pasta)): ler_log(pasta) for pasta in args.pastas}
    parametros = {os.path.basename(os.path.normpath(pasta)): ler_parametros(pasta) for pasta in args.pastas}

    # Figura: uma cor por execução; na loss, o treino em linha fina e a validação com marcadores
    fig, (ax_loss, ax_lr, ax_norma) = plt.subplots(1, 3, figsize=(17, 4.8))
    for nome, linhas in logs.items():
        cor = ax_loss.plot(*serie(linhas, "train_loss"), lw=0.8, alpha=0.5, label=f"{nome}, treino")[0].get_color()
        ax_loss.plot(*serie(linhas, "val_loss"), "o-", color=cor, label=f"{nome}, validação")
        ax_lr.plot(*serie(linhas, "lr"), color=cor, label=nome)
        ax_norma.plot(*serie(linhas, "grad_norm"), lw=0.8, color=cor, label=nome)
    for ax, titulo in [(ax_loss, "loss (cross-entropy por token)"), (ax_lr, "learning rate"),
                       (ax_norma, "norma do gradiente (antes do clip)")]:
        ax.set_title(titulo)
        ax.set_xlabel("tokens de treino")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    ax_norma.set_yscale("log")  # os picos ficam visíveis sem esmagar o resto
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.saida) or ".", exist_ok=True)  # ex.: runs/varredura_lr/ ainda não existe
    fig.savefig(args.saida + ".png", dpi=150)
    print(f"figura: {args.saida}.png\n")

    # Tabela: os valores finais são os da última linha (o passo final, que tem validação)
    print("| execução | val_loss final | val_ppl final | val_bpb final | menor val_loss | tokens/s (mediana) "
          "| pico do treino (GiB) | pico da execução (GiB) | tempo_s | parâmetros totais | ativos por token "
          "| FFN totais | FFN ativos | FLOPs/token teóricos | FLOPs/token executados |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for nome, linhas in logs.items():
        final = linhas[-1]
        val = [linha["val_loss"] for linha in linhas if linha["val_loss"] is not None]
        memoria = [linha["mem_pico_GiB"] for linha in linhas if linha["mem_pico_GiB"] is not None]
        # Pico do treino: o da última linha antes da 1ª validação, que roda em fp32 e sobe o pico da execução (sem
        # validação, como numa execução que divergiu cedo, o da última linha)
        primeira_val = next((i for i, linha in enumerate(linhas) if linha["val_loss"] is not None), len(linhas))
        pico_treino = linhas[primeira_val - 1]["mem_pico_GiB"] if primeira_val > 0 else None
        # Mediana, e não média: a 1ª linha de cada sessão inclui a compilação
        tokens_s = statistics.median(linha["tokens_s"] for linha in linhas)
        p = parametros[nome]
        print(f"| {nome} | {numero(final['val_loss'], '.4f')} | {numero(final['val_ppl'], '.2f')} "
              f"| {numero(final['val_bpb'], '.4f')} | {numero(min(val) if val else None, '.4f')} "
              f"| {tokens_s:,.0f} | {numero(pico_treino, '.3f')} | {numero(max(memoria) if memoria else None, '.3f')} "
              f"| {numero(final['tempo_s'], '.0f')} | {numero(p.get('totais'), ',')} "
              f"| {numero(p.get('ativos_por_token'), ',')} | {numero(p.get('ffn_totais'), ',')} "
              f"| {numero(p.get('ffn_ativos'), ',')} | {numero(p.get('flops_por_token_teoricos'), ',')} "
              f"| {numero(p.get('flops_por_token_executados'), ',')} |")


if __name__ == "__main__":
    main()
