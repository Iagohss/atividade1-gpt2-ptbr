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


def ler(nome):
    with open(os.path.join(CONFIGS, nome), "rb") as f:
        return tomllib.load(f)


def test_configs_moe_so_mudam_a_tabela_moe(cfg_base):
    # Os treinos 2 e 3 são a vanilla.toml mais [modelo.moe]: mesmo pipeline, cronograma, seed e lotes
    for nome, hidden in [("moe_ativos.toml", 512), ("moe_totais.toml", 128)]:
        cfg = ler(nome)
        assert chaves_diferentes(cfg_base, cfg) == {"modelo.moe"}, nome
        assert cfg["modelo"]["moe"] == {"n_especialistas": 8, "top_k": 2, "hidden_especialista": hidden,
                                        "alpha_aux": 0.01}
    # A ablação difere do treino 3 só no alpha_aux
    assert chaves_diferentes(ler("moe_totais.toml"), ler("moe_totais_sem_aux.toml")) == {"modelo.moe.alpha_aux"}
    assert ler("moe_totais_sem_aux.toml")["modelo"]["moe"]["alpha_aux"] == 0.0
    # As de reserva (regra de divergência) diferem da sua MoE só no peak_lr, e o nome do arquivo é o valor
    for base in ("moe_ativos", "moe_totais"):
        for valor in ("3.2e-3", "1.6e-3"):
            cfg = ler(f"{base}_lr{valor}.toml")
            assert chaves_diferentes(ler(f"{base}.toml"), cfg) == {"treino.peak_lr"}
            assert cfg["treino"]["peak_lr"] == float(valor)


def test_teste_cpu_moe_so_acrescenta_a_tabela_moe():
    assert chaves_diferentes(ler("teste_cpu.toml"), ler("teste_cpu_moe.toml")) == {"modelo.moe"}


def test_rope_so_acrescenta_a_chave_rope(cfg_base):
    # O treino 4 é a vanilla.toml mais rope = true: mesmo pipeline, cronograma, seed e lotes
    assert chaves_diferentes(cfg_base, ler("rope.toml")) == {"modelo.rope"}
    assert ler("rope.toml")["modelo"]["rope"] is True
