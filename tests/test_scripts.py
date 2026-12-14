import csv
import json
import os

import benchmark
import comparar

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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


def test_comparar_le_o_parametros_json_antigo_e_o_do_moe(tmp_path, treino_moe_completo, capsys):
    # runs/vanilla/ tem o parametros.json da Etapa 1 (sem FFN nem FLOPs); o MoE de teste tem o formato novo
    comparar.main([os.path.join(RAIZ, "runs", "vanilla"), str(treino_moe_completo), "--saida", str(tmp_path / "c")])
    linhas = {linha.split(" | ")[0].removeprefix("| "): linha.split(" | ")
              for linha in capsys.readouterr().out.splitlines() if linha.startswith("| ")}
    vanilla, moe = linhas["vanilla"], linhas["saida"]
    # Vanilla: os dois picos da Etapa 1 (treino até o passo 160 e execução, com a validação em fp32), os parâmetros
    # que o formato antigo tem e "—" nas 4 colunas que ele não tem
    assert vanilla[6:8] == ["1.466", "2.174"] and vanilla[9:11] == ["11,414,016", "11,414,016"]
    assert [c.strip(" |") for c in vanilla[11:15]] == ["—"] * 4
    with open(treino_moe_completo / "parametros.json", encoding="utf-8") as f:
        p = json.load(f)
    chaves = ["totais", "ativos_por_token", "ffn_totais", "ffn_ativos", "flops_por_token_teoricos",
              "flops_por_token_executados"]
    assert [c.strip(" |") for c in moe[9:15]] == [f"{p[c]:,}" for c in chaves]
    assert moe[6:8] == ["—", "—"]  # em CPU não há memória de pico
