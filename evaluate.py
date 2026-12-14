"""Avalia um checkpoint final num arquivo de texto: loss, perplexidade e bits por byte (BPB).

Uso: python evaluate.py --ckpt <final.pt> --arquivo <txt> --tokenizer <tokenizer.json> [--contexto N]

O texto passa pela mesma pré-tokenização do treino (documentos separados por <|endoftext|>) e é
avaliado em janelas sem sobreposição do tamanho do contexto, em fp32, pela mesma função da validação.
Com --contexto N, as janelas têm N tokens (a extrapolação do treino 4: só o modelo com RoPE roda acima
do contexto do treino).
"""
import argparse
import sys

import torch

from gptbr.dados import GPTDatasetTokens, TokenizadorUFCG, criar_loader_val, sha256_arquivo, tokenizar_documentos
from gptbr.metricas import avaliar, tabela_bytes_por_token
from gptbr.modelo import construir_modelo


def main(argv=None):
    parser = argparse.ArgumentParser(description="Calcula loss, perplexidade e BPB de um checkpoint final.")
    parser.add_argument("--ckpt", required=True, help="final.pt gravado pelo train.py")
    parser.add_argument("--arquivo", required=True, help="texto a avaliar, no formato do val.txt")
    parser.add_argument("--tokenizer", required=True, help="tokenizer.json usado no treino")
    parser.add_argument("--contexto", type=int, help="tokens por janela; o padrão é o contexto do treino")
    args = parser.parse_args(argv)

    final = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    tokenizador = TokenizadorUFCG(args.tokenizer)
    if tokenizador.sha256 != final["sha256_tokenizador"]:
        sys.exit("O tokenizer.json não é o do treino: o SHA-256 difere do salvo no checkpoint.")
    cfg = final["config"]
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    model = construir_modelo(cfg).to(dispositivo)
    model.load_state_dict(final["modelo"])

    with open(args.arquivo, encoding="utf-8") as f:
        ids = tokenizar_documentos(f.read(), tokenizador)
    contexto = args.contexto or cfg["modelo"]["context_length"]
    # Os tokens por lote do treino (64 × 256), para caber na T4: 32 janelas de 512 e 16 de 1024
    batch_size = cfg["treino"]["batch_size"] * cfg["modelo"]["context_length"] // contexto
    loader = criar_loader_val(GPTDatasetTokens(ids, contexto, contexto), batch_size)
    r = avaliar(model, loader, tabela_bytes_por_token(tokenizador))  # fora de autocast: fp32
    print(f"checkpoint: {args.ckpt}")
    print(f"sha256: {sha256_arquivo(args.ckpt)}")
    print(f"contexto: {contexto}")
    print(f"tokens avaliados: {r['tokens']}")
    print(f"bytes avaliados: {r['bytes']}")
    print(f"loss: {r['loss']!r}")
    print(f"perplexidade: {r['ppl']!r}")
    print(f"bpb: {r['bpb']!r}")


if __name__ == "__main__":
    main()
