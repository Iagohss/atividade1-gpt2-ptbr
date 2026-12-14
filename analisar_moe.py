"""Roteamento dos MoE na validação: o dump do roteamento e a análise da utilização e da especialização.

Uso:
  python analisar_moe.py dump --ckpt <final.pt> --data-dir <corpus> --cache-dir <cache> --out <pasta da execução>
  python analisar_moe.py analisar --run <pasta da execução> --data-dir <corpus> --cache-dir <cache>

dump: roda o modelo final (eager, fp32, eval) nas janelas e com o lote da validação do train.py e grava
<out>/roteamento_val.npz, com o top-k de cada camada (uint8) e o peso da 1ª escolha (fp16) em cada posição de
entrada. A janela w começa em w · contexto, e a posição j é o token de entrada ids_val[j]: as posições cobrem
ids_val[:janelas · contexto], e os tokens finais do último documento, que nunca são entrada, ficam de fora.

analisar: lê o npz, o moe.csv da execução, o val.txt, o val.parquet (sigla_centro, curso) e o tokenizador e grava
em <run>/analise/ as tabelas (analise.md), a figura da utilização (utilizacao.png) e os números (analise.json): a
utilização ao longo do treino com o veredito de colapso, a especialização por tipo de token e a especialização por
área, com o controle pela identidade do token. Os critérios são os pré-registrados em hipoteses/etapa2.md.
"""
import argparse
import csv
import json
import math
import os
import re
import sys
import unicodedata

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")  # sem janela: só grava o arquivo
import matplotlib.pyplot as plt  # noqa: E402

from gptbr.dados import SEP, GPTDatasetTokens, TokenizadorUFCG, criar_loader_val, pre_tokenizar  # noqa: E402
from gptbr.modelo import MoEFeedForward, construir_modelo  # noqa: E402
from train import LIMIAR_COLAPSO  # noqa: E402

RAIZ = os.path.dirname(os.path.abspath(__file__))

# Critérios pré-registrados (decididos pelo usuário em 2026-12-14; hipoteses/etapa2.md)
LIMIAR_ENTROPIA = 0.5  # colapso: numa camada, entropia normalizada da carga < 0,5 ou algum f_i < LIMIAR_COLAPSO...
PONTOS_SEGUIDOS = 2  # ...em 2 pontos de validação seguidos
LIFT_MINIMO = 2.0  # especialização por tipo de token: algum especialista com lift ≥ 2...
PISO_CATEGORIA = 0.01  # ...numa categoria com ≥ 1% dos tokens do val
DESVIO_MINIMO = 0.1  # especialização por área: |P(e|c)/P_esperado(e|c) − 1| ≥ 0,1...
DOCS_MINIMOS = 20  # ...num par cuja área tem ≥ 20 documentos
CONTAGEM_MINIMA = 50  # tokens de maior lift: só pares (token, especialista) com ≥ 50 ocorrências
CENTROS_MINIMOS = 3  # o controle é repetido só com os tokens que aparecem em ≥ 3 centros
TOP_TOKENS = 8  # tokens de maior lift listados por especialista

# Categorias de token: cada token recebe a primeira que valer, nesta ordem
CATEGORIAS = ["citação", "número", "pontuação", "palavra funcional", "outros"]
# Citação no formato (AUTOR, ano), com as variantes (SILVA; SOUZA, 2010), (SILVA et al., 2010), (SILVA, 2010, p. 12)
# e várias obras na mesma citação, (SILVA, 2010; SOUZA, 2012): sobrenomes em maiúsculas, como na ABNT
MAIUSCULA = "A-ZÁÀÂÃÉÊÍÓÔÕÚÜÇ"
AUTOR = rf"[{MAIUSCULA}][{MAIUSCULA}'\-]+(?: [{MAIUSCULA}][{MAIUSCULA}'\-]+)*(?: et al\.?)?"
OBRA = rf"{AUTOR}(?:; {AUTOR})*, \d{{4}}[a-z]?(?:, p\. ?\d+(?:-\d+)?)?"
REGEX_CITACAO = re.compile(rf"\({OBRA}(?:; {OBRA})*\)")
# Palavras funcionais: artigos, preposições e contrações, conjunções, pronomes e a negação (classes fechadas)
PALAVRAS_FUNCIONAIS = frozenset("""
a o as os um uma uns umas
de do da dos das em no na nos nas ao aos à às por pelo pela pelos pelas para com sem sob sobre entre até desde num numa
deste desta neste nesta desse dessa nesse nessa
e ou mas nem que se como porque pois quando onde não
ele ela eles elas lhe lhes isso isto este esta estes estas esse essa esses essas aquele aquela seu sua seus suas
qual quais cujo cuja
""".split())
# Agrupamento dos centros homogêneos nas áreas do enunciado (decidido em 2026-12-14); os outros são multidisciplinares
AREA_DO_CENTRO = {"CCBS": "saúde", "CEEI": "engenharias", "CCT": "engenharias", "CTRN": "engenharias",
                  "CCJS": "direito", "CH": "humanidades"}
MACROAREAS = os.path.join(RAIZ, "configs", "macroareas_curso.csv")  # curso -> macroárea (decidido em 2026-12-14)


def dump(args):
    """Grava <out>/roteamento_val.npz: o top-k de cada camada e o peso da 1ª escolha em cada posição do val."""
    final = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = final["config"]
    tokenizador = TokenizadorUFCG(os.path.join(args.data_dir, "tokenizer_16k", "tokenizer.json"))
    if tokenizador.sha256 != final["sha256_tokenizador"]:
        sys.exit("O tokenizer.json não é o do treino: o SHA-256 difere do salvo no checkpoint.")
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    model = construir_modelo(cfg).to(dispositivo)
    model.load_state_dict(final["modelo"])
    model.eval()
    # As mesmas janelas e o mesmo lote da validação do train.py
    contexto = cfg["modelo"]["context_length"]
    ids_val = pre_tokenizar(os.path.join(args.data_dir, "val.txt"), tokenizador, args.cache_dir)
    loader = criar_loader_val(GPTDatasetTokens(ids_val, contexto, contexto), cfg["treino"]["batch_size"])
    moes = [m for m in model.modules() if isinstance(m, MoEFeedForward)]
    capturado = [[] for _ in moes]  # por camada, (top-k, peso da 1ª escolha) de cada lote, em ordem

    def gancho(camada):
        def guardar(modulo, entradas, saida):
            x = entradas[0]  # a entrada do MoE, (lote, contexto, d)
            _, _, pesos, idx = modulo.rotear(x.reshape(-1, x.shape[-1]))  # a mesma conta do forward
            capturado[camada].append((idx.to(torch.uint8).cpu(), pesos[:, 0].half().cpu()))
        return guardar

    for camada, m in enumerate(moes):
        m.register_forward_hook(gancho(camada))
    with torch.no_grad():  # fp32, fora do autocast, como o avaliar
        for input_batch, _ in loader:
            model(input_batch.to(dispositivo))
    topk = np.stack([torch.cat([idx for idx, _ in lotes]).numpy() for lotes in capturado])  # (camadas, N, k)
    peso_1a = np.stack([torch.cat([peso for _, peso in lotes]).numpy() for lotes in capturado])  # (camadas, N)
    assert topk.shape[1] == len(loader.dataset) * contexto  # uma linha por posição de entrada, na ordem das janelas
    os.makedirs(args.out, exist_ok=True)
    destino = os.path.join(args.out, "roteamento_val.npz")
    # Num .tmp.npz e depois os.replace, como o salvar_atomico: uma queda no meio nunca deixa o destino truncado
    np.savez_compressed(destino.replace(".npz", ".tmp.npz"), topk=topk, peso_1a=peso_1a)
    os.replace(destino.replace(".npz", ".tmp.npz"), destino)
    print(f"{destino}: {topk.shape[0]} camadas, {topk.shape[1]:,} posições")


def documento_de_cada_posicao(ids, eot_id):
    """Índice do documento de cada posição: cumsum EXCLUSIVO dos eot, para o eot ficar no documento que ele fecha."""
    return np.concatenate([[0], np.cumsum(ids == eot_id)[:-1]])


def categoria(texto, ini, fim, citacoes):
    """Índice em CATEGORIAS do token que ocupa texto[ini:fim]; citacoes: os trechos (a, b) casados pela regex."""
    trecho = texto[ini:fim]
    inicio = ini + len(trecho) - len(trecho.lstrip())  # o token traz o espaço que o precede: as regras olham o resto
    s = "".join(trecho.split())  # os caracteres que não são espaço
    if s and any(a <= inicio and fim <= b for a, b in citacoes):
        return 0  # citação: o token fica dentro de um trecho casado (o ano de uma citação é citação, não número)
    if s and all(c.isdigit() for c in s):
        return 1  # número
    if s and all(unicodedata.category(c)[0] in "PS" for c in s):
        return 2  # pontuação: categorias Unicode P* (pontuação) e S* (símbolos)
    # Palavra inteira: um "de" que começa "desenvolvimento" não é a preposição
    inteira = (inicio == 0 or not texto[inicio - 1].isalnum()) and (fim == len(texto) or not texto[fim].isalnum())
    if inteira and s.lower() in PALAVRAS_FUNCIONAIS:
        return 3  # palavra funcional
    return 4  # outros (inclui os tokens só de espaço, como a quebra de linha)


def categorias(textos, tokenizador, ids):
    """Categoria de cada posição de ids (o val inteiro, com os eot, que ficam com −1)."""
    cats = np.full(len(ids), -1, dtype=np.int8)
    pos = 0
    for texto, codificado in zip(textos, tokenizador.tok.encode_batch(textos)):
        n = len(codificado.ids)
        assert np.array_equal(np.asarray(codificado.ids), ids[pos:pos + n]), "os ids não batem com os do cache"
        citacoes = [m.span() for m in REGEX_CITACAO.finditer(texto)]
        cats[pos:pos + n] = [categoria(texto, ini, fim, citacoes) for ini, fim in codificado.offsets]
        assert ids[pos + n] == tokenizador.eot_id
        pos += n + 1  # o eot que fecha o documento
    assert pos == len(ids)
    return cats


def contar(linhas, colunas, n_linhas, n_colunas, pesos=None):
    """Tabela de contagens (n_linhas × n_colunas) dos pares (linhas[i], colunas[i])."""
    return np.bincount(linhas * n_colunas + colunas, weights=pesos, minlength=n_linhas * n_colunas).reshape(
        n_linhas, n_colunas)


def contagens_por_especialista(grupos, n_grupos, escolhas, E):
    """n(grupo, e) pela 1ª escolha e pelas k escolhas; escolhas: (posições, k), grupos: (posições,)."""
    primeira = contar(grupos, escolhas[:, 0].astype(np.int64), n_grupos, E)
    todas = sum(contar(grupos, escolhas[:, j].astype(np.int64), n_grupos, E) for j in range(escolhas.shape[1]))
    return primeira, todas


def entropia(p):
    """Entropia em bits de uma distribuição (as entradas zero não contam)."""
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def controle_de_area(areas, n_areas, toks, n_toks, escolhas, E):
    """P(e|c) e P_esperado(e|c) = Σ_tok P(tok|c) · P(e|tok), pela 1ª escolha e pelas k escolhas.

    P(e|tok) é estimado nas mesmas posições: o esperado é o que a área daria só pela composição do vocabulário.
    """
    n_area = np.bincount(areas, minlength=n_areas)  # posições por área
    p_tok_dado_area = contar(areas, toks, n_areas, n_toks) / np.maximum(n_area, 1)[:, None]  # (áreas, V)
    por_tok = contagens_por_especialista(toks, n_toks, escolhas, E)  # (1ª escolha, k escolhas), cada uma (V, E)
    por_area = contagens_por_especialista(areas, n_areas, escolhas, E)  # idem, (áreas, E)
    resultado = {}
    for nome, n_tok_e, n_area_e in zip(["1a", "k"], por_tok, por_area):
        p_e_dado_tok = n_tok_e / np.maximum(n_tok_e.sum(axis=1, keepdims=True), 1)  # cada linha soma 1 (ou 0)
        resultado[nome] = {"observado": n_area_e / np.maximum(n_area_e.sum(axis=1, keepdims=True), 1),
                           "esperado": p_tok_dado_area @ p_e_dado_tok}  # (áreas, V) @ (V, E)
    return resultado


def tabela_md(cabecalho, linhas):
    """Tabela em markdown."""
    saida = ["| " + " | ".join(cabecalho) + " |", "|" + "---|" * len(cabecalho)]
    saida += ["| " + " | ".join(str(c) for c in linha) + " |" for linha in linhas]
    return "\n".join(saida)


def rotulo(tokenizador, i):
    """O texto do token entre aspas, com o | escapado para a tabela em markdown."""
    return repr(tokenizador.decode([int(i)])).replace("|", "\\|")


def utilizacao(moe, L, E, pasta):
    """Figura da utilização ao longo do treino (moe.csv) e o veredito de colapso pelo critério pré-registrado."""
    fig, eixos = plt.subplots(3, L, figsize=(4.2 * L, 9), squeeze=False)
    val = moe[moe["val_c0_entropia"].notna()]  # as linhas dos pontos de validação
    veredito = {}
    for c in range(L):
        ax_f, ax_h, ax_n = eixos[:, c]
        for i in range(E):
            ax_f.plot(moe["tokens"], moe[f"c{c}_f{i}"], lw=0.8, label=f"e{i}")
        ax_f.axhline(1 / E, color="k", ls="--", lw=0.8)  # carga uniforme
        ax_f.axhline(LIMIAR_COLAPSO, color="r", ls=":", lw=0.8)
        ax_f.set_title(f"camada {c}: f_i (1ª escolha), treino")
        ax_h.plot(moe["tokens"], moe[f"c{c}_entropia"], lw=0.8, label="treino")
        ax_h.plot(val["tokens"], val[f"val_c{c}_entropia"], "o-", label="val")
        ax_h.axhline(LIMIAR_ENTROPIA, color="r", ls=":", lw=0.8)
        ax_h.set_ylim(0, 1.05)
        ax_h.set_title(f"camada {c}: entropia normalizada da carga")
        ax_n.plot(moe["tokens"], moe[f"c{c}_abaixo"], lw=0.8, label="treino")
        ax_n.plot(val["tokens"], val[f"val_c{c}_abaixo"], "o-", label="val")
        ax_n.set_title(f"camada {c}: especialistas com f_i < {LIMIAR_COLAPSO}")
        for ax in (ax_f, ax_h, ax_n):
            ax.set_xlabel("tokens de treino")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=6)
        # Critério: a condição vale em PONTOS_SEGUIDOS pontos de validação seguidos
        condicao = ((val[f"val_c{c}_entropia"] < LIMIAR_ENTROPIA) | (val[f"val_c{c}_abaixo"] > 0)).tolist()
        seguidos = [all(condicao[p:p + PONTOS_SEGUIDOS]) for p in range(len(condicao) - PONTOS_SEGUIDOS + 1)]
        veredito[f"camada {c}"] = {
            "condicao_por_ponto": condicao,
            "colapso": any(seguidos),
            # o passo em que o critério se cumpre: o último dos pontos seguidos
            "passo_do_colapso": (int(val["passo"].iloc[seguidos.index(True) + PONTOS_SEGUIDOS - 1])
                                 if any(seguidos) else None),
            "entropia_val_final": float(val[f"val_c{c}_entropia"].iloc[-1]),
            "f_val_final": [float(val[f"val_c{c}_f{i}"].iloc[-1]) for i in range(E)],
        }
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "utilizacao.png"), dpi=120)
    plt.close(fig)
    return {"colapso": any(v["colapso"] for v in veredito.values()), "por_camada": veredito}


def analisar(args):
    """Grava <run>/analise/: analise.md, utilizacao.png e analise.json."""
    pasta = os.path.join(args.run, "analise")
    os.makedirs(pasta, exist_ok=True)
    roteamento = np.load(os.path.join(args.run, "roteamento_val.npz"))
    topk = roteamento["topk"]  # (camadas, N, k)
    L, N, k = topk.shape
    moe = pd.read_csv(os.path.join(args.run, "moe.csv"))
    E = sum(1 for coluna in moe.columns if re.fullmatch(r"c0_f\d+", coluna))

    # Posições -> documentos -> metadados (centro e curso)
    tokenizador = TokenizadorUFCG(os.path.join(args.data_dir, "tokenizer_16k", "tokenizer.json"))
    ids_val = pre_tokenizar(os.path.join(args.data_dir, "val.txt"), tokenizador, args.cache_dir)
    with open(os.path.join(args.data_dir, "val.txt"), encoding="utf-8") as f:
        textos = [d for d in f.read().split(SEP) if d.strip()]
    meta = pd.read_parquet(os.path.join(args.data_dir, "val.parquet"), columns=["sigla_centro", "curso", "texto"])
    assert meta["texto"].tolist() == textos, "o val.txt e o val.parquet não estão na mesma ordem"
    eot = ids_val == tokenizador.eot_id
    doc_inteiro = documento_de_cada_posicao(ids_val, tokenizador.eot_id)
    assert eot.sum() == len(textos) and doc_inteiro[-1] == len(textos) - 1  # um eot por documento, o último no fim
    cats_inteiro = categorias(textos, tokenizador, ids_val)
    # Só as N posições de entrada do npz, sem os eot
    manter = ~eot[:N]
    toks = ids_val[:N][manter].astype(np.int64)
    doc = doc_inteiro[:N][manter]
    cats = cats_inteiro[:N][manter].astype(np.int64)
    escolhas = topk[:, manter, :]  # (camadas, posições sem eot, k)
    n_pos = len(toks)

    # Conferência: as contagens das k escolhas no npz (todas as posições) são a carga do val na última linha do moe.csv
    ultima = moe.iloc[-1]
    carga_npz = [np.bincount(topk[c].ravel(), minlength=E).tolist() for c in range(L)]
    carga_csv = [[int(ultima[f"val_c{c}_carga{i}"]) for i in range(E)] for c in range(L)]
    conferencia = {"carga_npz": carga_npz, "carga_moe_csv": carga_csv, "confere": carga_npz == carga_csv}

    resultado = {"posicoes": N, "posicoes_sem_eot": n_pos, "documentos": len(textos), "conferencia": conferencia,
                 "utilizacao": utilizacao(moe, L, E, pasta)}
    md = [f"# Roteamento na validação: {os.path.basename(os.path.normpath(args.run))}", "",
          f"Posições do npz: {N:,} (sem os eot: {n_pos:,}), {len(textos)} documentos, {L} camadas, E = {E}, k = {k}.",
          f"Conferência (contagens das k escolhas no npz = carga do val na última linha do moe.csv): "
          f"{'confere' if conferencia['confere'] else 'NÃO CONFERE'}.", ""]

    # Utilização ao longo do treino e colapso
    md += ["## Utilização e colapso", "",
           f"Critério: numa camada, entropia normalizada da carga do val < {LIMIAR_ENTROPIA} ou algum f_i < "
           f"{LIMIAR_COLAPSO}, em {PONTOS_SEGUIDOS} pontos de validação seguidos (f pela 1ª escolha). Figura: "
           f"`utilizacao.png`.", ""]
    linhas = [[camada, f"{v['entropia_val_final']:.3f}", " ".join(f"{x:.3f}" for x in v["f_val_final"]),
               "".join("x" if c else "." for c in v["condicao_por_ponto"]), "sim" if v["colapso"] else "não",
               v["passo_do_colapso"] or "—"] for camada, v in resultado["utilizacao"]["por_camada"].items()]
    md += [tabela_md(["camada", "entropia (val, fim)", "f_i (val, fim)", "condição por ponto", "colapso", "passo"],
                     linhas), "", f"**Colapso: {'sim' if resultado['utilizacao']['colapso'] else 'não'}.**", ""]

    # Especialização por tipo de token
    taxa_base = np.bincount(cats, minlength=len(CATEGORIAS)) / n_pos
    resultado["taxas_base"] = dict(zip(CATEGORIAS, taxa_base.tolist()))
    md += ["## Especialização por tipo de token", "",
           "Taxas-base no val (posições sem eot): " + ", ".join(f"{c} {100 * t:.2f}%" for c, t in
                                                              zip(CATEGORIAS, taxa_base)) + ".",
           f"Lift = P(categoria | e)/P(categoria). Critério: algum especialista, em alguma camada, com lift ≥ "
           f"{LIFT_MINIMO} pela 1ª escolha numa categoria com ≥ {100 * PISO_CATEGORIA:.0f}% dos tokens. Tokens de maior "
           f"lift P(tok|e)/P(tok) entre os pares com ≥ {CONTAGEM_MINIMA} ocorrências.", ""]
    n_tok = np.bincount(toks, minlength=tokenizador.n_vocab)
    achados_token = []
    lifts = {}
    for c in range(L):
        primeira, todas = contagens_por_especialista(cats, len(CATEGORIAS), escolhas[c], E)  # (categorias, E)
        tok_1a, tok_k = contagens_por_especialista(toks, tokenizador.n_vocab, escolhas[c], E)  # (V, E)
        # P(categoria | e) / P(categoria); um especialista sem nenhum token fica com lift 0, e uma categoria ausente
        # do val, com lift NaN
        base = np.where(taxa_base > 0, taxa_base, np.nan)[:, None]
        lift_1a = (primeira / np.maximum(primeira.sum(axis=0), 1)) / base
        lift_k = (todas / np.maximum(todas.sum(axis=0), 1)) / base
        lifts[f"camada {c}"] = {"1a": lift_1a.T.tolist(), "k": lift_k.T.tolist()}
        linhas = []
        for e in range(E):
            listas = []
            for contagem in (tok_1a, tok_k):
                candidatos = np.flatnonzero(contagem[:, e] >= CONTAGEM_MINIMA)
                # P(tok | e) / P(tok), só nos candidatos (todos têm n(tok) ≥ CONTAGEM_MINIMA)
                lift_tok = (contagem[candidatos, e] / contagem[:, e].sum()) / (n_tok[candidatos] / n_pos)
                ordem = np.argsort(-lift_tok)[:TOP_TOKENS]
                listas.append(", ".join(f"{rotulo(tokenizador, candidatos[j])} ({lift_tok[j]:.1f})" for j in ordem))
            linhas.append([e, f"{primeira[:, e].sum() / n_pos:.3f}"] + [f"{x:.2f}" for x in lift_1a[:, e]]
                          + [f"{x:.2f}" for x in lift_k[:, e]] + listas)
            for j, nome in enumerate(CATEGORIAS):
                if taxa_base[j] >= PISO_CATEGORIA and lift_1a[j, e] >= LIFT_MINIMO:
                    achados_token.append({"camada": c, "especialista": e, "categoria": nome, "lift": lift_1a[j, e]})
        md += [f"### Camada {c}", "", tabela_md(
            ["e", "f (1ª)"] + [f"{n} (1ª)" for n in CATEGORIAS] + [f"{n} (k)" for n in CATEGORIAS]
            + ["tokens de maior lift (1ª escolha)", "tokens de maior lift (k escolhas)"], linhas), ""]
    resultado["especializacao_token"] = {"lifts": lifts, "achados": achados_token, "veredito": bool(achados_token)}
    md += [f"**Especialização por tipo de token: {'sim' if achados_token else 'não'}** "
           f"({len(achados_token)} pares especialista × categoria passam do critério).", ""]

    # Especialização por área: centros, áreas do agrupamento de centros e macroáreas por curso
    with open(MACROAREAS, encoding="utf-8") as f:
        macroarea = {linha["curso"]: linha["macroarea"] for linha in csv.DictReader(f)}
    faltando = sorted(set(meta["curso"]) - set(macroarea))
    assert not faltando, f"cursos sem macroárea em {MACROAREAS}: {faltando}"
    centros_doc = meta["sigla_centro"].to_numpy()
    agrupamentos = {"centro": centros_doc,
                    "área do centro": np.array([AREA_DO_CENTRO.get(s, "multidisciplinar") for s in centros_doc]),
                    "macroárea do curso": meta["curso"].map(macroarea).to_numpy()}
    # Tokens que aparecem em ≥ CENTROS_MINIMOS centros: o controle repetido só com eles
    nomes_centro, centro_pos = np.unique(centros_doc[doc], return_inverse=True)
    em_centros = (contar(toks, centro_pos, tokenizador.n_vocab, len(nomes_centro)) > 0).sum(axis=1)
    comuns = em_centros[toks] >= CENTROS_MINIMOS
    md += ["## Especialização por área", "",
           f"P(e|c)/P(e) e P(e|c)/P_esperado(e|c), com P_esperado(e|c) = Σ_tok P(tok|c) · P(e|tok), pela 1ª escolha. "
           f"P(e|tok) é estimado no próprio val: um token que só aparece numa área leva o contexto dela para o "
           f"esperado, e o efeito de área encolhe; por isso o controle é repetido só com os tokens que aparecem em ≥ "
           f"{CENTROS_MINIMOS} centros ({comuns.sum():,} das {n_pos:,} posições). Critério: |P(e|c)/P_esperado(e|c) − 1|"
           f" ≥ {DESVIO_MINIMO} em algum par cuja área tem ≥ {DOCS_MINIMOS} documentos. NMI = I(E;C)/√(H(E)·H(C)).", ""]
    resultado["especializacao_area"] = {}
    for agrupamento, area_doc in agrupamentos.items():
        nomes, area_doc_idx = np.unique(area_doc, return_inverse=True)
        area = area_doc_idx[doc]
        docs_area = np.bincount(area_doc_idx, minlength=len(nomes))
        validas = docs_area >= DOCS_MINIMOS
        md += [f"### Por {agrupamento}", "", tabela_md(
            ["área", "documentos", "tokens"],
            [[n, docs_area[i], f"{(area == i).sum():,}"] for i, n in enumerate(nomes)]), ""]
        r_area = {"areas": nomes.tolist(), "documentos": docs_area.tolist(),
                  "tokens": np.bincount(area, minlength=len(nomes)).tolist(), "camadas": {}}
        achados_area = []
        for c in range(L):
            todos = controle_de_area(area, len(nomes), toks, tokenizador.n_vocab, escolhas[c], E)
            restrito = controle_de_area(area[comuns], len(nomes), toks[comuns], tokenizador.n_vocab,
                                        escolhas[c][comuns], E)
            p_e = np.bincount(escolhas[c][:, 0], minlength=E) / n_pos
            p_e_sem_zero = np.where(p_e > 0, p_e, np.nan)  # um especialista sem tokens dá razão NaN, e não inf
            obs, esp = todos["1a"]["observado"], todos["1a"]["esperado"]
            desvio = obs / np.where(esp > 0, esp, np.nan) - 1
            desvio_restrito = restrito["1a"]["observado"] / np.where(restrito["1a"]["esperado"] > 0,
                                                                      restrito["1a"]["esperado"], np.nan) - 1
            conjunta = contar(area, escolhas[c][:, 0].astype(np.int64), len(nomes), E) / n_pos
            h_e, h_c = entropia(conjunta.sum(axis=0)), entropia(conjunta.sum(axis=1))
            info = h_e + h_c - entropia(conjunta.ravel())  # I(E;C) = H(E) + H(C) − H(E,C)
            nmi = info / math.sqrt(h_e * h_c) if h_e > 0 and h_c > 0 else 0.0
            for i in np.flatnonzero(validas):
                for e in range(E):
                    if abs(desvio[i, e]) >= DESVIO_MINIMO:
                        achados_area.append({"camada": c, "area": nomes[i], "especialista": e,
                                             "desvio": float(desvio[i, e]),
                                             "desvio_tokens_comuns": float(desvio_restrito[i, e])})
            r_area["camadas"][f"camada {c}"] = {
                "nmi": nmi, "informacao_mutua_bits": info, "p_e": p_e.tolist(),
                "razao_observada": np.nan_to_num(obs / p_e_sem_zero).tolist(),
                "desvio_controle": np.nan_to_num(desvio).tolist(),
                "desvio_controle_tokens_comuns": np.nan_to_num(desvio_restrito).tolist(),
                "desvio_controle_k_escolhas": np.nan_to_num(
                    todos["k"]["observado"] / np.where(todos["k"]["esperado"] > 0, todos["k"]["esperado"], np.nan)
                    - 1).tolist()}
            cab = ["e"] + [f"{n} ({docs_area[i]} docs)" for i, n in enumerate(nomes)]
            md += [f"Camada {c}: NMI = {nmi:.4f} (I = {info:.4f} bits). P(e|c)/P(e):", "",
                   tabela_md(cab, [[e] + [f"{obs[i, e] / p_e_sem_zero[e]:.3f}" for i in range(len(nomes))]
                                   for e in range(E)]),
                   "", f"Camada {c}: P(e|c)/P_esperado(e|c) − 1, com todos os tokens e, entre parênteses, só com os "
                   f"tokens de ≥ {CENTROS_MINIMOS} centros:", "",
                   tabela_md(cab, [[e] + [f"{desvio[i, e]:+.3f} ({desvio_restrito[i, e]:+.3f})"
                                          for i in range(len(nomes))] for e in range(E)]), ""]
        r_area["achados"] = achados_area
        r_area["veredito"] = bool(achados_area)
        resultado["especializacao_area"][agrupamento] = r_area
        md += [f"**Especialização por {agrupamento}, além do vocabulário: {'sim' if achados_area else 'não'}** "
               f"({len(achados_area)} pares passam do critério).", ""]

    with open(os.path.join(pasta, "analise.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(pasta, "analise.json"), "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=1, default=float)
    print(f"{pasta}: analise.md, analise.json e utilizacao.png | colapso: {resultado['utilizacao']['colapso']} | "
          f"por token: {resultado['especializacao_token']['veredito']} | conferência: {conferencia['confere']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Dump e análise do roteamento dos MoE na validação.")
    sub = parser.add_subparsers(dest="comando", required=True)
    p_dump = sub.add_parser("dump", help="grava o roteamento do modelo final no val em <out>/roteamento_val.npz")
    p_dump.add_argument("--ckpt", required=True, help="final.pt gravado pelo train.py")
    p_dump.add_argument("--out", required=True, help="pasta da execução")
    p_analise = sub.add_parser("analisar", help="tabelas, figura e números em <run>/analise/")
    p_analise.add_argument("--run", required=True, help="pasta da execução, com o moe.csv e o roteamento_val.npz")
    for p in (p_dump, p_analise):
        p.add_argument("--data-dir", required=True, help="pasta com val.txt, val.parquet e tokenizer_16k/")
        p.add_argument("--cache-dir", required=True, help="pasta do cache .npy da pré-tokenização")
    args = parser.parse_args(argv)
    if args.comando == "dump":
        dump(args)
    else:
        analisar(args)


if __name__ == "__main__":
    main()
