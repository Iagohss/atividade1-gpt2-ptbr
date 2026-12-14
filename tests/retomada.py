"""Teste de retomada: treino sem queda (A) contra treino com duas quedas e um checkpoint truncado (B).

Uso: python tests/retomada.py --config configs/teste_cpu.toml --corpus <dir> --cache-dir <cache> [--dispositivo cpu|cuda]

O nome não começa com test_, então o pytest não o coleta. Cada sessão de treino é um subprocesso do
train.py, como sessões diferentes do Colab. Em CPU a igualdade tem de ser exata (com MoE, também a do
moe.csv); com CUDA, roda A duas vezes para medir o ruído da GPU. A pasta temporária não é apagada (o
evaluate.py usa o final.pt).
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib

import torch

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from gptbr.dados import SEP, TokenizadorUFCG, sha256_arquivo  # noqa: E402
from train import COLUNAS, pontos_validacao  # noqa: E402

N_DOCS_VAL = 3
COMPARADAS = [c for c in COLUNAS if c not in ("tokens_s", "mem_pico_GiB", "tempo_s")]  # o resto não depende do relógio
LOSSES = ["train_loss", "val_loss"]


def preparar_corpus(corpus, destino, contexto, batch_size, ckpt_every):
    """Copia os primeiros documentos: ~50 passos ou mais, num total não divisível por 10 e com algum
    checkpoint (fora o final) num ponto de validação."""
    os.makedirs(os.path.join(destino, "tokenizer_16k"))
    shutil.copy(os.path.join(corpus, "tokenizer_16k", "tokenizer.json"), os.path.join(destino, "tokenizer_16k"))
    tok = TokenizadorUFCG(os.path.join(destino, "tokenizer_16k", "tokenizer.json"))
    with open(os.path.join(corpus, "train.txt"), encoding="utf-8") as f:
        docs = [d for d in f.read().split(SEP) if d.strip()]
    n_tokens, n = 0, 0
    while True:
        n_tokens += len(tok.encode(docs[n])) + 1  # + <|endoftext|>
        n += 1
        total = len(range(0, n_tokens - contexto, contexto)) // batch_size  # janelas como no GPTDatasetTokens
        coincide = set(range(ckpt_every, total, ckpt_every)) & pontos_validacao(total)
        if total >= 50 and total % 10 and coincide:
            break
    with open(os.path.join(corpus, "val.txt"), encoding="utf-8") as f:
        val = [d for d in f.read().split(SEP) if d.strip()][:N_DOCS_VAL]
    for nome, escolhidos in [("train", docs[:n]), ("val", val)]:
        with open(os.path.join(destino, f"{nome}.txt"), "w", encoding="utf-8") as f:
            f.write("".join(d + SEP for d in escolhidos))  # mesmo formato do original
    return total


def ler_csv(caminho):
    with open(caminho, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    por_passo = {int(linha["passo"]): linha for linha in linhas}
    assert len(por_passo) == len(linhas), f"passos repetidos em {caminho}: a retomada não reescreveu o log"
    return por_passo


def max_dif(a, b, passos, colunas):
    """Maior |a - b| nas colunas e passos dados; campo vazio ou NaN de um lado só conta como infinito."""
    pior = 0.0
    for p in passos:
        for c in colunas:
            x, y = a[p][c], b[p][c]
            if x != y:
                # max() ignora NaN (max(0.0, nan) == 0.0): NaN de um lado só conta como infinito
                pior = max(pior, abs(float(x) - float(y)) if x and y and "nan" not in (x, y) else float("inf"))
    return pior


def main():
    parser = argparse.ArgumentParser(description="Compara um treino sem queda com um treino retomado.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--corpus", required=True, help="pasta com train.txt, val.txt e tokenizer_16k/")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--dispositivo", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    cuda = args.dispositivo == "cuda"
    assert not cuda or torch.cuda.is_available(), "--dispositivo cuda, mas nenhuma GPU visível"

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    treino = cfg["treino"]
    tmp = tempfile.mkdtemp(prefix="retomada_")
    print(f"Pasta temporária: {tmp}")
    corpus = os.path.join(tmp, "corpus")
    total = preparar_corpus(args.corpus, corpus, cfg["modelo"]["context_length"], treino["batch_size"],
                            treino["ckpt_every"])

    # Quedas: no 1º checkpoint + 2 passos (dentro do warmup) e no 1º checkpoint depois do warmup + 2
    warmup = int(treino["warmup_frac"] * total)
    ckpts = list(range(treino["ckpt_every"], total, treino["ckpt_every"])) + [total]
    c1 = ckpts[0]
    c2 = next(c for c in ckpts if c > warmup)
    anterior = c2 - treino["ckpt_every"]  # o checkpoint que a retomada usa quando o de c2 está truncado
    print(f"total={total} warmup={warmup} checkpoints={ckpts} quedas em {c1 + 2} e {c2 + 2}")
    assert total % 10, "o total de passos não pode ser divisível por 10"
    assert c1 + 2 <= warmup, "a queda 1 tem de cair dentro do warmup"
    assert c2 + 2 < total, "a queda 2 tem de cair antes do fim"
    assert set(ckpts[:-1]) & pontos_validacao(total), "nenhum checkpoint coincide com um ponto de validação"

    env = dict(os.environ)
    if not cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""  # sempre CPU, também numa máquina com GPU

    def treinar(nome, *extras):
        cmd = [sys.executable, "train.py", "--config", os.path.abspath(args.config), "--data-dir", corpus,
               "--cache-dir", os.path.abspath(args.cache_dir), "--out", os.path.join(tmp, nome), *extras]
        print("$", " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=RAIZ, env=env, capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"train.py falhou:\n{r.stdout}\n{r.stderr}")
        for linha in r.stdout.splitlines():
            if not linha.startswith("passo "):
                print("   ", linha)
        return r.stdout

    def guardar_log(nome):
        """Cópia do log.csv da sessão que caiu, antes da retomada reescrevê-lo."""
        destino = os.path.join(tmp, nome)
        shutil.copy(os.path.join(tmp, "B", "log.csv"), destino)
        return ler_csv(destino)

    # Execução A: do início ao fim, sem queda (com CUDA, duas vezes, para medir o ruído da GPU)
    treinar("A1")
    A1 = ler_csv(os.path.join(tmp, "A1", "log.csv"))
    assert max(A1) == total
    if cuda:
        treinar("A2")
        A2 = ler_csv(os.path.join(tmp, "A2", "log.csv"))

    # Execução B: queda 1, retomada, queda 2, checkpoint mais recente truncado, retomada até o fim
    treinar("B", "--resume", "--max-steps", str(c1 + 2))
    queda1 = guardar_log("log_queda1.csv")
    saida = treinar("B", "--resume", "--max-steps", str(c2 + 2))
    assert f"ckpt_{c1:06d}.pt" in saida
    queda2 = guardar_log("log_queda2.csv")
    truncado = os.path.join(tmp, "B", "ckpt", f"ckpt_{c2:06d}.pt")
    with open(truncado, "r+b") as f:
        f.truncate(os.path.getsize(truncado) // 2)  # gravação interrompida no Drive
    saida = treinar("B", "--resume")
    assert "ilegível" in saida and f"Retomando de {os.path.join(tmp, 'B', 'ckpt', f'ckpt_{anterior:06d}.pt')}" in saida
    B = ler_csv(os.path.join(tmp, "B", "log.csv"))
    assert sorted(B) == sorted(A1)

    refeitos1 = range(c1 + 1, c1 + 3)
    refeitos2 = range(anterior + 1, c2 + 3)
    final_a = torch.load(os.path.join(tmp, "A1", "final.pt"), map_location="cpu", weights_only=True)["modelo"]
    final_b = torch.load(os.path.join(tmp, "B", "final.pt"), map_location="cpu", weights_only=True)["modelo"]
    dif_pesos = max((final_a[k].float() - final_b[k].float()).abs().max().item() for k in final_a)
    sha_a, sha_b = sha256_arquivo(os.path.join(tmp, "A1", "final.pt")), sha256_arquivo(os.path.join(tmp, "B", "final.pt"))
    escalas = {p: A1[p]["escala_amp"] for p in (c1, anterior, c2)}
    mudou = [p for p in sorted(A1) if A1[p]["escala_amp"] and float(A1[p]["escala_amp"]) != 65536.0]
    print(f"escala_amp nos checkpoints usados na retomada: {escalas}")
    # A restauração do GradScaler só é exercitada se a escala já mudou num checkpoint carregado (c1 ou anterior)
    print("escala_amp mudou antes de algum checkpoint usado na retomada: "
          + (f"sim (primeira mudança no passo {mudou[0]})" if mudou and mudou[0] <= anterior else "não"))

    if not cuda:
        # Sem CUDA, qualquer diferença é bug: igualdade exata em todas as colunas que não dependem do relógio
        for nome, a, passos in [("passos refeitos após a queda 1", queda1, refeitos1),
                                ("passos refeitos após a queda 2", queda2, refeitos2), ("A contra B", A1, sorted(A1))]:
            dif = max_dif(a, B, passos, COMPARADAS)
            assert dif == 0, f"{nome}: o log difere (maior diferença {dif:.3e}; na loss, {max_dif(a, B, passos, LOSSES):.3e})"
        assert all(torch.equal(final_a[k], final_b[k]) for k in final_a), "pesos finais diferem"
        assert sha_a == sha_b, "SHA-256 dos final.pt diferem"
        if "moe" in cfg["modelo"]:  # o moe.csv vai no checkpoint e é regravado na retomada, como o log.csv
            moe_a = ler_csv(os.path.join(tmp, "A1", "moe.csv"))  # ler_csv recusa passo repetido
            moe_b = ler_csv(os.path.join(tmp, "B", "moe.csv"))
            colunas = list(moe_a[total])  # nenhuma coluna do moe.csv depende do relógio
            faltam = sorted(set(moe_a) - set(moe_b))  # uma retomada que não restaura o moe.csv perde as linhas antigas
            assert sorted(moe_b) == sorted(moe_a), f"o moe.csv de B tem outros passos (faltam {faltam[:5]}...)"
            dif = max_dif(moe_a, moe_b, sorted(moe_a), colunas)
            assert dif == 0, f"moe.csv difere (maior diferença {dif:.3e})"
            print(f"OK: as {len(moe_a)} linhas do moe.csv ({len(colunas)} colunas) são idênticas em A1 e B")
        print(f"OK: passos refeitos {list(refeitos1)} e {list(refeitos2)}, as {len(A1)} linhas do CSV "
              f"({', '.join(COMPARADAS)}) e os pesos finais são idênticos; SHA-256 dos final.pt = {sha_a}")
    else:
        refeito = max(max_dif(queda1, B, refeitos1, LOSSES), max_dif(queda2, B, refeitos2, LOSSES))
        ruido = max_dif(A2, A1, sorted(A1), LOSSES)
        desvio = max_dif(B, A1, sorted(A1), LOSSES)
        print(f"passos refeitos: max|loss B - sessão que caiu| = {refeito:.3e} (limite 1e-4)")
        print(f"ruído da GPU:    max|A2 - A1| = {ruido:.3e}")
        print(f"retomada:        max|B - A1| = {desvio:.3e} (limite 10 x ruído = {10 * ruido:.3e})")
        print(f"pesos finais:    max|B - A1| = {dif_pesos:.3e}; SHA-256 iguais: {sha_a == sha_b}")
        if refeito > 1e-4 or desvio > 10 * ruido:
            sys.exit("FALHOU")
        print("OK")

    ultima = B[total]
    print(f"Última linha do CSV de B: val_loss={ultima['val_loss']} val_bpb={ultima['val_bpb']}")
    print(f"Confira com: python evaluate.py --ckpt {os.path.join(tmp, 'B', 'final.pt')} "
          f"--arquivo {os.path.join(corpus, 'val.txt')} --tokenizer {os.path.join(corpus, 'tokenizer_16k', 'tokenizer.json')}")
    print(f"Pasta temporária (não apagada): {tmp}")


if __name__ == "__main__":
    main()
