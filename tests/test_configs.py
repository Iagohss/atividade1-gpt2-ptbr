import glob
import os
import tomllib

from train import diferencas_config

CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


def chaves_diferentes(salva, atual):
    """As chaves (ex.: "treino.peak_lr") em que duas configs diferem."""
    return {d.split(":")[0] for d in diferencas_config(salva, atual)}


def test_configs_da_varredura_so_mudam_o_peak_lr(cfg_base):
    valores = []
    for caminho in sorted(glob.glob(os.path.join(CONFIGS, "varredura_lr", "peak_*.toml"))):
        with open(caminho, "rb") as f:
            cfg = tomllib.load(f)
        valor = os.path.basename(caminho).removeprefix("peak_").removesuffix(".toml")
        assert cfg["treino"]["peak_lr"] == float(valor)  # o nome do arquivo (e da pasta de saída) é o valor
        assert chaves_diferentes(cfg_base, cfg) <= {"treino.peak_lr"}, caminho
        valores.append(float(valor))
    assert sorted(valores) == [4e-4, 8e-4, 1.6e-3, 3.2e-3, 6.4e-3, 1.28e-2]  # os dois últimos: adendo 1


def test_teste_gpu_so_muda_warmup_log_e_checkpoint(cfg_base):
    with open(os.path.join(CONFIGS, "teste_gpu.toml"), "rb") as f:
        cfg = tomllib.load(f)
    assert chaves_diferentes(cfg_base, cfg) <= {"treino.warmup_frac", "treino.log_every", "treino.ckpt_every"}
