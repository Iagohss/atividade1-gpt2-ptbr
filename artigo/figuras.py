"""Figuras do artigo, desenhadas dos logs versionados em runs/: artigo/figuras/curvas-val e utilizacao, em PDF (LaTeX)
e em PNG (Word e Google Docs).

Uso, da raiz do repositório: python artigo/figuras.py
Uma execução que ainda não está em runs/ fica de fora. Os PNGs do comparar.py (17 polegadas de largura) e do
analisar_moe.py (16,8) ficam ilegíveis na largura da página; estas têm 6 polegadas e leem as mesmas colunas.
"""
import os

import matplotlib

matplotlib.use("Agg")  # sem janela: só grava os arquivos
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# o vanilla da mesma sessão entra nas curvas: a diferença entre os dois vanillas mede a variação entre execuções
TREINOS = {"vanilla": "vanilla", "vanilla_etapa2": "vanilla, mesma sessão", "moe_ativos": "MoE, mesmos ativos",
           "moe_totais": "MoE, mesmos totais", "moe_totais_sem_aux": "MoE, totais, sem aux", "rope": "RoPE"}
SAIDA = os.path.join("artigo", "figuras")
plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3})


def pontos_de_validacao(nome, arquivo, coluna):
    """As linhas de runs/<nome>/<arquivo> em que a coluna tem valor (os 10 pontos de validação); None sem o arquivo."""
    caminho = os.path.join("runs", nome, arquivo)
    return pd.read_csv(caminho).dropna(subset=[coluna]) if os.path.exists(caminho) else None


def curvas_val():
    """Val_loss em cada ponto de validação e a diferença para a do vanilla no mesmo ponto (os tokens são os mesmos)."""
    vanilla = pontos_de_validacao("vanilla", "log.csv", "val_loss").set_index("tokens")["val_loss"]
    fig, (ax, ax_dif) = plt.subplots(1, 2, figsize=(6, 1.85))
    for nome, rotulo in TREINOS.items():
        log = pontos_de_validacao(nome, "log.csv", "val_loss")
        if log is None:
            continue
        milhoes = log["tokens"] / 1e6
        ax.plot(milhoes, log["val_loss"], "o-", ms=2.5, lw=1, label=rotulo)
        if nome != "rope":  # o RoPE fica de 0,24 a 0,55 abaixo e esmagaria a escala das diferenças dos MoE
            ax_dif.plot(milhoes, log["val_loss"].to_numpy() - vanilla[log["tokens"]].to_numpy(), "o-", ms=2.5, lw=1)
    ax.set(xlabel="tokens de treino (milhões)", ylabel="val_loss")
    ax_dif.set(xlabel="tokens de treino (milhões)", ylabel="diferença para o vanilla")
    baixo, alto = ax.get_ylim()
    ax.set_ylim(baixo, alto + 0.9 * (alto - baixo))  # espaço acima das curvas para a legenda
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    for formato in ("pdf", "png"):
        fig.savefig(os.path.join(SAIDA, f"curvas-val.{formato}"), dpi=300)


def utilizacao():
    """Entropia normalizada da carga da 1ª escolha no val, por camada, em cada MoE, com o limiar de colapso (0,5)."""
    moes = {nome: pontos_de_validacao(nome, "moe.csv", "val_c0_entropia")
            for nome in ("moe_ativos", "moe_totais", "moe_totais_sem_aux")}
    moes = {nome: tabela for nome, tabela in moes.items() if tabela is not None}
    if not moes:
        return
    fig, eixos = plt.subplots(1, len(moes), figsize=(6, 1.75), sharey=True, squeeze=False)
    for ax, (nome, tabela) in zip(eixos[0], moes.items()):
        # val_c<l>_entropia; a val_c<l>_entropia_roteador termina em _roteador e fica de fora
        for coluna in [c for c in tabela.columns if c.startswith("val_c") and c.endswith("_entropia")]:
            ax.plot(tabela["tokens"] / 1e6, tabela[coluna], "o-", ms=2.5, lw=1,
                    label=f"camada {coluna.split('_')[1][1:]}")
        ax.axhline(0.5, color="gray", ls="--", lw=0.8)  # o limiar do colapso de hipoteses/etapa2.md
        ax.set(title=TREINOS[nome], xlabel="tokens de treino (milhões)", ylim=(0, 1.02))
    eixos[0][0].set_ylabel("entropia da carga")
    eixos[0][0].legend(loc="lower left")
    fig.tight_layout()
    for formato in ("pdf", "png"):
        fig.savefig(os.path.join(SAIDA, f"utilizacao.{formato}"), dpi=300)


if __name__ == "__main__":
    os.makedirs(SAIDA, exist_ok=True)
    curvas_val()
    utilizacao()
