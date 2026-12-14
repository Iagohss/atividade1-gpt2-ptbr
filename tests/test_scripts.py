import csv
import os

import benchmark
import comparar


def test_benchmark_em_cpu_grava_as_6_linhas_e_os_perfis(tmp_path, corpus_mini, config_cpu):
    # Teste de fumaça: em CPU não há memória de pico, nvidia-smi nem kernels de GPU no perfil
    saida = tmp_path / "benchmark"
    benchmark.main(["--config", config_cpu, "--data-dir", str(corpus_mini), "--cache-dir", str(corpus_mini / "cache"),
                    "--out", str(saida), "--passos", "3", "--aquecimento", "2", "--perfil"])
    with open(saida / "benchmark.csv", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    nomes = [nome for nome, *_ in benchmark.CONFIGURACOES]
    assert [linha["config"] for linha in linhas] == nomes
    assert all(float(linha["tokens_s"]) > 0 for linha in linhas)
    assert linhas[4]["compile"] == "True" and linhas[4]["compile_ok"] == "True"  # a conferência do compile
    for nome in nomes:
        assert (saida / f"perfil_{nome}.txt").stat().st_size > 0
    assert "MATH" in (saida / "backends_sdpa.txt").read_text(encoding="utf-8")


def test_comparar_gera_a_figura_e_a_tabela(tmp_path, treino_completo, capsys):
    for nome in ("run_a", "run_b"):
        os.makedirs(tmp_path / nome)
        (tmp_path / nome / "log.csv").write_bytes((treino_completo / "log.csv").read_bytes())
    # A pasta do prefixo ainda não existe, como runs/varredura_lr/ na Fase B
    comparar.main([str(tmp_path / "run_a"), str(tmp_path / "run_b"), "--saida", str(tmp_path / "nova" / "curvas")])
    assert (tmp_path / "nova" / "curvas.png").stat().st_size > 0
    with open(treino_completo / "log.csv", encoding="utf-8") as f:
        ultima = list(csv.DictReader(f))[-1]
    linhas = [linha for linha in capsys.readouterr().out.splitlines() if linha.startswith("| run_")]
    assert len(linhas) == 2 and all(f"| {float(ultima['val_loss']):.4f} |" in linha for linha in linhas)
