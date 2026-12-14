import os
import shutil

import pytest
import torch

from gptbr.checkpoint import (carregar_ultimo_checkpoint, estado_treino, listar_checkpoints,
                              restaurar_treino, salvar_checkpoint)
from gptbr.dados import sha256_arquivo
from gptbr.modelo import GPTModel
from train import criar_otimizador

CFG_MINUSCULO = {"vocab_size": 50, "context_length": 8, "emb_dim": 16, "n_heads": 2, "n_layers": 1,
                 "drop_rate": 0.1, "qkv_bias": False}


def montar(seed):
    torch.manual_seed(seed)
    model = GPTModel(CFG_MINUSCULO)
    return model, criar_otimizador(model, 0.1, adamw_fused=True), torch.amp.GradScaler("cpu")  # fused, como no treino


def passo(model, optimizer, scaler, estourar=False):
    loss = model(torch.randint(0, 50, (2, 8))).logsumexp(-1).mean()
    scaler.scale(loss).backward()
    if estourar:
        model.out_head.weight.grad[0, 0] = float("inf")  # como um overflow do fp16
    scaler.unscale_(optimizer)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)


def estado(model, optimizer, scaler, passos):
    return estado_treino(model, optimizer, scaler, passos, passos * 16, 1.5 * passos, {"seed": 1},
                         "perm", "tok", f"passo\n{passos}\n", f"passo,tokens\n{passos},{passos * 16}\n")


def test_ida_e_volta_preserva_tudo(tmp_path):
    model, optimizer, scaler = montar(seed=1)
    passo(model, optimizer, scaler)
    passo(model, optimizer, scaler, estourar=True)  # o scaler pula o passo e reduz a escala
    assert scaler.get_scale() == 2.0**15
    salvo = estado(model, optimizer, scaler, 12)
    salvar_checkpoint(str(tmp_path), salvo)

    caminho, lido = carregar_ultimo_checkpoint(str(tmp_path))
    assert os.path.basename(caminho) == "ckpt_000012.pt"
    model2, optimizer2, scaler2 = montar(seed=2)  # outros pesos, outro RNG
    restaurar_treino(lido, model2, optimizer2, scaler2)
    torch.testing.assert_close(model2.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(optimizer2.state_dict(), optimizer.state_dict(), rtol=0, atol=0)
    assert scaler2.state_dict() == scaler.state_dict()
    assert torch.equal(torch.get_rng_state(), salvo["rng_cpu"])
    for chave in ["passos_concluidos", "tokens_vistos", "tempo_s", "config", "sha256_permutacao",
                  "sha256_tokenizador", "log_csv", "moe_csv"]:
        assert lido[chave] == salvo[chave]


def test_tmp_deixado_por_uma_queda_nao_atrapalha(tmp_path):
    model, optimizer, scaler = montar(seed=1)
    salvar_checkpoint(str(tmp_path), estado(model, optimizer, scaler, 4))
    (tmp_path / "ckpt_000008.pt.tmp").write_bytes(b"gravacao interrompida")
    assert [os.path.basename(c) for c in listar_checkpoints(str(tmp_path))] == ["ckpt_000004.pt"]
    assert carregar_ultimo_checkpoint(str(tmp_path))[1]["passos_concluidos"] == 4
    salvar_checkpoint(str(tmp_path), estado(model, optimizer, scaler, 8))  # regrava o .tmp e o substitui
    assert sorted(os.listdir(tmp_path)) == ["ckpt_000004.pt", "ckpt_000008.pt"]


def test_checkpoint_mais_recente_truncado_usa_o_anterior(tmp_path):
    model, optimizer, scaler = montar(seed=1)
    for passos in (4, 8, 12):
        salvar_checkpoint(str(tmp_path), estado(model, optimizer, scaler, passos))
    assert sorted(os.listdir(tmp_path)) == ["ckpt_000008.pt", "ckpt_000012.pt"]  # mantém os 2 mais recentes
    recente = tmp_path / "ckpt_000012.pt"
    recente.write_bytes(recente.read_bytes()[: recente.stat().st_size // 2])  # gravação interrompida
    caminho, lido = carregar_ultimo_checkpoint(str(tmp_path))
    assert os.path.basename(caminho) == "ckpt_000008.pt" and lido["passos_concluidos"] == 8


def arquivos(pasta):
    """SHA-256 de cada arquivo da pasta, pelo caminho relativo."""
    return {os.path.relpath(os.path.join(raiz, nome), pasta): sha256_arquivo(os.path.join(raiz, nome))
            for raiz, _, nomes in os.walk(pasta) for nome in nomes}


def test_sem_resume_saida_existente_aborta_sem_tocar_em_nada(treino_interrompido, tmp_path, treinar):
    saida = shutil.copytree(treino_interrompido, tmp_path / "saida")
    antes = arquivos(saida)
    with pytest.raises(SystemExit, match="use --resume"):
        treinar(saida)
    assert arquivos(saida) == antes


def test_config_diferente_aborta_a_retomada(treino_interrompido, tmp_path, treinar, config_cpu):
    saida = shutil.copytree(treino_interrompido, tmp_path / "saida")
    outra = tmp_path / "outra.toml"
    outra.write_text(open(config_cpu, encoding="utf-8").read().replace("peak_lr = 4e-4", "peak_lr = 1e-3"),
                     encoding="utf-8")
    with pytest.raises(SystemExit, match=r"treino\.peak_lr: checkpoint=0\.0004, config=0\.001"):
        treinar(saida, "--resume", config=outra)


def test_permutacao_diferente_aborta_a_retomada(treino_interrompido, tmp_path, treinar):
    saida = shutil.copytree(treino_interrompido, tmp_path / "saida")
    caminho = listar_checkpoints(saida / "ckpt")[-1]
    salvo = torch.load(caminho, weights_only=True)
    salvo["sha256_permutacao"] = "0" * 64
    torch.save(salvo, caminho)
    with pytest.raises(SystemExit, match="permutação"):
        treinar(saida, "--resume")


def test_final_existente_nao_e_sobrescrito(treino_completo, tmp_path, treinar):
    saida = shutil.copytree(treino_completo, tmp_path / "saida")
    antes = sha256_arquivo(saida / "final.pt")
    with pytest.raises(SystemExit, match="não é sobrescrito"):
        treinar(saida, "--resume")
    assert sha256_arquivo(saida / "final.pt") == antes
