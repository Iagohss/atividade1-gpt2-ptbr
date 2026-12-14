import csv
import math
import tomllib

import pytest
import torch
import torch._functorch.config

import benchmark
from gptbr.modelo import GPTModel, construir_modelo
from train import calc_loss_batch, criar_calc_loss, criar_otimizador, lr_no_passo, pontos_validacao

CFG_MINUSCULO = {"vocab_size": 50, "context_length": 8, "emb_dim": 16, "n_heads": 2, "n_layers": 1,
                 "drop_rate": 0.1, "qkv_bias": False}

# Forma do cronograma da base, decidida em 2026-12-12: warmup de 5% de 1.675 passos (83), initial_lr 3e-5 e
# min_lr 1e-6. O pico de 4e-4 é só um exemplo: o peak_lr sai da varredura
LR_BASE = dict(peak_lr=4e-4, initial_lr=3e-5, min_lr=1e-6, warmup_steps=83, total_training_steps=1675)


def test_grupos_de_weight_decay(cfg_base):
    model = construir_modelo(cfg_base)
    com_decay, sem_decay = criar_otimizador(model, 0.1, cfg_base["treino"]["adamw_fused"]).param_groups
    assert len(com_decay["params"]) == 27 and sum(p.numel() for p in com_decay["params"]) == 11_403_264
    assert len(sem_decay["params"]) == 30 and sum(p.numel() for p in sem_decay["params"]) == 10_752
    assert (com_decay["weight_decay"], sem_decay["weight_decay"]) == (0.1, 0.0)


def test_lr_no_passo_zero_e_no_fim_do_warmup():
    assert lr_no_passo(0, **LR_BASE) == 3e-5
    assert lr_no_passo(83, **LR_BASE) == 4e-4


def test_lr_continuo_na_troca_e_perto_de_min_lr_no_fim():
    lrs = [lr_no_passo(passo, **LR_BASE) for passo in range(1675)]
    incremento = (4e-4 - 3e-5) / 83
    assert math.isclose(lrs[83] - lrs[82], incremento, rel_tol=1e-9)  # a troca é um degrau igual aos do warmup
    assert all(a >= b for a, b in zip(lrs[83:], lrs[84:]))  # depois do pico, o cosseno só desce
    assert lrs[-1] == pytest.approx(1e-6, rel=1e-3)  # o último passo usa progress = 1591/1592 < 1


def test_pontos_de_validacao_da_base():
    assert sorted(pontos_validacao(1675)) == [167, 335, 502, 670, 837, 1005, 1172, 1340, 1507, 1675]


def test_log_valida_nos_pontos_de_10_por_cento_e_no_ultimo_passo(treino_completo):
    # Pega o erro de comparar `passo` (0-based) em vez de `passo + 1`: a validação de 100% não dispararia
    with open(treino_completo / "log.csv", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    total = int(linhas[-1]["passo"])
    com_val = [int(linha["passo"]) for linha in linhas if linha["val_loss"]]
    assert com_val == sorted(pontos_validacao(total)) and com_val[-1] == total


def test_otimizador_do_c0_nao_e_fused_nem_for_loop_e_o_do_c3_e_fused(cfg_base):
    model = construir_modelo(cfg_base)
    for i, fused in [(0, None), (3, True)]:
        nome, cfg = benchmark.config_da(cfg_base, i)
        grupos = criar_otimizador(model, 0.1, cfg["treino"]["adamw_fused"]).param_groups
        # C0: fused e foreach None, o padrão (foreach na CUDA); fused=False forçaria o for-loop, um "antes" lento
        assert all(g["fused"] is fused and g["foreach"] is None for g in grupos), nome


def test_passos_com_e_sem_fused_dao_os_mesmos_parametros():
    finais = []
    for adamw_fused in (False, True):
        torch.manual_seed(1)
        model = GPTModel(CFG_MINUSCULO).eval()  # eval: sem dropout
        optimizer = criar_otimizador(model, 0.1, adamw_fused)
        lotes = torch.Generator().manual_seed(0)
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            for param_group in optimizer.param_groups:
                param_group["lr"] = 1e-3
            model(torch.randint(0, 50, (2, 8), generator=lotes)).logsumexp(-1).mean().backward()
            optimizer.step()
        finais.append(model.state_dict())
    torch.testing.assert_close(finais[0], finais[1])  # outra ordem das contas: iguais até o arredondamento


def test_fused_pula_o_passo_com_inf_e_corta_a_escala_a_metade():
    torch.manual_seed(1)
    model = GPTModel(CFG_MINUSCULO)
    optimizer = criar_otimizador(model, 0.1, adamw_fused=True)
    scaler = torch.amp.GradScaler("cpu")
    for estourar in (False, True):
        antes = {k: v.clone() for k, v in model.state_dict().items()}
        optimizer.zero_grad(set_to_none=True)
        for param_group in optimizer.param_groups:
            param_group["lr"] = 1e-3
        scaler.scale(model(torch.randint(0, 50, (2, 8))).logsumexp(-1).mean()).backward()
        if estourar:
            model.out_head.weight.grad[0, 0] = float("inf")  # como um overflow do fp16
        scaler.unscale_(optimizer)
        scaler.step(optimizer)  # no fused, o kernel recebe found_inf e não atualiza nada
        scaler.update()
    assert all(optimizer.state[p]["step"].item() == 1 for p in model.parameters())  # o 2º passo não conta
    assert scaler.get_scale() == 2.0**15
    torch.testing.assert_close(model.state_dict(), antes, rtol=0, atol=0)


def test_loss_compilada_igual_a_eager(config_cpu):
    with open(config_cpu, "rb") as f:
        cfg = tomllib.load(f)
    torch._dynamo.reset()  # isola o teste dos grafos compilados por outros testes
    torch.manual_seed(cfg["seed"])
    model = construir_modelo(cfg).eval()  # sem dropout: o dropout compilado usa outro gerador
    x, y = torch.randint(0, 16000, (2, 8, 32), generator=torch.Generator().manual_seed(0))
    compilada = criar_calc_loss(compilar=True)
    torch.testing.assert_close(compilada(x, y, model), calc_loss_batch(x, y, model))  # fp32
    # Sob autocast fp16, com o backward fora dele: a mesma conferência que o benchmark faz no C4
    dif_loss, pior_grad = benchmark.conferir_compile(model, compilada, torch.amp.GradScaler("cpu"), x, y)
    assert dif_loss <= 1e-3 and pior_grad <= 1e-2


def test_conferencia_do_compile_reprova_gradiente_nan(config_cpu):
    with open(config_cpu, "rb") as f:
        cfg = tomllib.load(f)
    torch.manual_seed(cfg["seed"])
    model = construir_modelo(cfg)
    x, y = torch.randint(0, 16000, (2, 8, 32), generator=torch.Generator().manual_seed(0))

    def com_nan(input_batch, target_batch, model):
        # Como um kernel compilado errado: NaN no gradiente de um parâmetro que não é o 1º de model.parameters()
        model.final_norm.scale.register_hook(lambda grad: torch.full_like(grad, float("nan")))
        return calc_loss_batch(input_batch, target_batch, model)

    _, pior_grad = benchmark.conferir_compile(model, com_nan, torch.amp.GradScaler("cpu"), x, y)
    assert not pior_grad <= 1e-2  # o max do Python ignoraria esse NaN e aprovaria


def test_treino_com_compile_liga_a_opcao_do_backward_e_salva_sem_orig_mod(tmp_path, treinar, config_cpu):
    texto = open(config_cpu, encoding="utf-8").read().replace("compile = false", "compile = true")
    assert "compile = true" in texto
    config = tmp_path / "teste_cpu_compile.toml"
    config.write_text(texto, encoding="utf-8")
    saida = tmp_path / "saida"
    torch._dynamo.reset()
    # Sem monkeypatch: depois do teardown dele, a opção some do módulo
    with torch._functorch.config.patch(backward_pass_autocast="same_as_forward"):
        treinar(saida, "--max-steps", "4", config=config)
        assert torch._functorch.config.backward_pass_autocast == "off"  # o train.main ligou a opção
    # O 1º checkpoint da teste_cpu.toml é o do passo 4; o model compilado salvaria as chaves com _orig_mod.
    estado = torch.load(saida / "ckpt" / "ckpt_000004.pt", map_location="cpu", weights_only=True)
    assert estado["modelo"] and not [k for k in estado["modelo"] if "_orig_mod." in k]
