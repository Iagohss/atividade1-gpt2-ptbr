"""Checkpoint com tudo o que a retomada exata precisa (problema 1 do notebook), gravado de forma atômica."""
import glob
import os

import torch


def estado_treino(model, optimizer, scaler, passos_concluidos, tokens_vistos, tempo_s, cfg,
                  sha256_permutacao, sha256_tokenizador, log_csv, moe_csv):
    """Estado de treino só com tipos aceitos por torch.load(weights_only=True).

    log_csv e moe_csv: o texto dos CSVs até este passo, regravado na retomada; moe_csv é None no vanilla.
    """
    return {
        "modelo": model.state_dict(),
        "otimizador": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        # Lotes a pular no loader e, como o LR é função pura do passo, também o estado do scheduler
        "passos_concluidos": passos_concluidos,
        "tokens_vistos": tokens_vistos,
        "tempo_s": tempo_s,
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "config": cfg,
        "sha256_permutacao": sha256_permutacao,
        "sha256_tokenizador": sha256_tokenizador,
        "log_csv": log_csv,
        "moe_csv": moe_csv,
    }


def salvar_atomico(objeto, caminho):
    """torch.save num .tmp e depois os.replace: uma queda no meio nunca deixa o destino truncado."""
    torch.save(objeto, caminho + ".tmp")
    os.replace(caminho + ".tmp", caminho)


def listar_checkpoints(dir_ckpt):
    """Checkpoints gravados por inteiro (o padrão ignora .tmp), do mais antigo ao mais recente."""
    return sorted(glob.glob(os.path.join(dir_ckpt, "ckpt_*.pt")))


def salvar_checkpoint(dir_ckpt, estado):
    """Grava ckpt_<passos>.pt e mantém só os 2 mais recentes."""
    salvar_atomico(estado, os.path.join(dir_ckpt, f"ckpt_{estado['passos_concluidos']:06d}.pt"))
    # Apaga o mais antigo só agora, com o novo no lugar: no Drive (FUSE) o os.replace não garante
    # atomicidade, e a defesa contra um arquivo corrompido é o checkpoint anterior
    for antigo in listar_checkpoints(dir_ckpt)[:-2]:
        os.remove(antigo)


def carregar_ultimo_checkpoint(dir_ckpt):
    """Do mais recente para o mais antigo, devolve (caminho, estado) do primeiro que carregar."""
    for caminho in reversed(listar_checkpoints(dir_ckpt)):
        try:
            # map_location="cpu": set_rng_state recusa tensores na GPU; load_state_dict move o resto
            return caminho, torch.load(caminho, map_location="cpu", weights_only=True)
        except Exception as erro:  # ex.: arquivo truncado por uma queda durante a gravação
            print(f"Checkpoint ilegível, tentando o anterior: {caminho} ({erro})")
    raise RuntimeError(f"Nenhum checkpoint legível em {dir_ckpt}")


def restaurar_treino(estado, model, optimizer, scaler):
    """Carrega pesos, otimizador e GradScaler já construídos; restaura o RNG por último."""
    model.load_state_dict(estado["modelo"])
    optimizer.load_state_dict(estado["otimizador"])  # leva os momentos do AdamW para o device dos parâmetros
    scaler.load_state_dict(estado["scaler"])
    # Por último: construir o modelo consome o RNG, e o dropout do próximo passo tem de partir do estado salvo
    torch.set_rng_state(estado["rng_cpu"])
    if estado["rng_cuda"]:
        # Só a cuda:0, a única que o treino usa: um checkpoint do Kaggle "T4 x2" (2 estados) retoma numa máquina de 1 GPU
        torch.cuda.set_rng_state(estado["rng_cuda"][0])
