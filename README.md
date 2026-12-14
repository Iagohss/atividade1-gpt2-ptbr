# Atividade 1 — GPT-2 do zero em português (trilha de pós-graduação)

GPT-2 do livro *Build a Large Language Model (From Scratch)* (Raschka), treinado no corpus de introduções
de trabalhos acadêmicos da UFCG, com o loop do Apêndice D, precisão mista, checkpoint com retomada exata
e avaliação em bits por byte (BPB).

Estado: **Etapa 1** (treino 1, vanilla com treino otimizado) feita em 2026-12-14; o checkpoint da semana 1 está na
seção 9. Há o vanilla com as
quatro otimizações exigidas (AMP fp16 com GradScaler, SDPA, AdamW fused e `torch.compile`) ligadas pela config,
o `benchmark.py` (tokens/s e memória de pico antes e depois), a varredura de `peak_lr`, o `comparar.py`, o
treino com retomada, o `evaluate.py`, os testes e o roteiro do Colab/Kaggle. Ficam para as próximas etapas os
dois MoE (treinos 2 e 3) e a modificação do treino 4.

## 1. Ambiente e corpus

**Local (sem GPU).** Python 3.11 ou mais novo (o código usa `tomllib` e `hashlib.file_digest`). A venv fica
fora do repositório:

```bash
python3 -m venv ../.venv-atividade1
source ../.venv-atividade1/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Os comandos abaixo supõem a venv ativada (`source ../.venv-atividade1/bin/activate`).

Versões testadas localmente: Python 3.14.4, torch 2.15.0+cpu, tokenizers 0.23.3, numpy 2.5.5 e pytest 9.2.0.
O `requirements.txt` não traz o torch nem fixa o numpy, porque o Colab e o Kaggle já vêm com os seus.

**Corpus.** Fica fora do repositório. Localmente, em `../corpus/corpus_ufcg_introducoes_alunos/`, com
`train.txt`, `val.txt` e `tokenizer_16k/`. No Colab, o notebook baixa o zip do professor e o extrai em
`/content/corpus`. No Kaggle, ele usa o corpus anexado como dataset (em `/kaggle/input`) ou o baixa em
`/tmp/corpus`.

**Colab e Kaggle.** O roteiro de execução é `notebooks/atividade1_colab.ipynb`: detecta o ambiente, confere o
torch, baixa o corpus, obtém o código e imprime a impressão digital dele, roda a seção da Etapa 1 (benchmark,
teste de retomada na GPU, varredura de `peak_lr` e zip das saídas), os testes, o antes e o depois dos 4
problemas do notebook do professor e o treino. No Colab, a saída vai para o Drive
(`MyDrive/Atividade1_checkpoints`); no Kaggle, para `/kaggle/working`, com *Settings › Persistence ›
Files only* ligado. O torch precisa ser o 2.9 ou mais novo (opção `backward_pass_autocast`, seção 4).

**Mesma plataforma.** O benchmark e todos os treinos rodam na mesma plataforma, a T4 do Colab: os tokens/s e a
memória de pico do vanilla vão ser comparados com os dos MoE, e números de GPUs diferentes não se comparam.

## 2. Um comando por experimento

Todos os comandos rodam da raiz do repositório. `<corpus>` é a pasta do corpus; `<saída>` é o Drive ou o
`/kaggle/working`.

| O quê | Comando |
|---|---|
| Testes (CPU) | `python -m pytest` (com `CORPUS_DIR=<corpus>` se o corpus não estiver no lugar padrão) |
| Teste de retomada (CPU, igualdade exata) | `python tests/retomada.py --config configs/teste_cpu.toml --corpus <corpus> --cache-dir cache` |
| Teste de retomada (GPU) | `python tests/retomada.py --config configs/teste_gpu.toml --corpus <corpus> --cache-dir /tmp/cache_retomada --dispositivo cuda` |
| Benchmark das otimizações (GPU) | `python benchmark.py --config configs/vanilla.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/benchmark --perfil` |
| Treino 1: varredura de `peak_lr`, um treino por valor (`4e-4`, `8e-4`, `1.6e-3`, `3.2e-3` e, do adendo 1, `6.4e-3` e `1.28e-2`) | `python train.py --config configs/varredura_lr/peak_<valor>.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/peak_<valor> --resume` |
| Treino 1: vanilla (config final) | `python train.py --config configs/vanilla.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/vanilla --resume` |
| BPB de um checkpoint | `python evaluate.py --ckpt <saída>/runs/vanilla/final.pt --arquivo <corpus>/val.txt --tokenizer <corpus>/tokenizer_16k/tokenizer.json` |
| Curvas e tabela de várias execuções | `python comparar.py runs/peak_4e-4 runs/peak_8e-4 runs/peak_1.6e-3 runs/peak_3.2e-3 runs/peak_6.4e-3 runs/peak_1.28e-2 --saida runs/varredura_lr/curvas` |
| Impressão digital do código | `LC_ALL=C sha256sum benchmark.py comparar.py evaluate.py gptbr/*.py train.py \| sha256sum` |

Com `--resume`, o mesmo comando inicia o treino (se não há checkpoint) ou o retoma do checkpoint mais
recente. Sem `--resume`, uma saída que já tem `log.csv` ou checkpoint faz o treino abortar sem tocar em
nada. O `train.py` grava em `<saída>/runs/<nome>/`:

- `log.csv`: uma linha a cada `log_every` passos, nos 10 pontos de validação e no último passo (passo,
  tokens, lr, train_loss, val_loss, val_ppl, val_bpb, grad_norm, escala_amp, tokens_s, mem_pico_GiB, tempo_s);
- `ambiente.jsonl`: uma linha por sessão (passo inicial, checkpoint usado, versões de Python, torch, CUDA,
  Triton e tokenizers, GPU, threads, data e a impressão digital do código, que o `train.py` também imprime);
- `parametros.json`: parâmetros totais e ativos, com e sem embeddings, e a divisão com e sem weight decay;
- `ckpt/ckpt_<passo>.pt`: os 2 checkpoints de retomada mais recentes;
- `final.pt`, `final.sha256` e `amostras.txt`: pesos finais, hash e amostras gulosas dos 3 prompts fixos.

O `evaluate.py` imprime loss, perplexidade, BPB, os tokens e bytes avaliados e o SHA-256 do checkpoint, e
aborta se o `tokenizer.json` não for o do treino. Ele constrói o modelo pela config salva no checkpoint, com
a atenção do livro ou a SDPA.

O `benchmark.py` grava em `<saída>/runs/benchmark/`: `benchmark.csv` (uma linha por configuração, sobrescrito a
cada execução), `perfil_<config>.txt` (com `--perfil`) e `backends_sdpa.txt` (seção 8). O `comparar.py` lê o
`log.csv` de cada pasta, grava `<prefixo>.png` (loss de treino e de validação, LR e norma do gradiente contra
os tokens) e imprime uma tabela em markdown com a val_loss, a perplexidade e o BPB finais, a menor val_loss, a
mediana dos tokens/s (a 1ª linha de cada sessão inclui a compilação), a memória de pico e o `tempo_s`.

## 3. Checkpoints finais

| Experimento | Arquivo | SHA-256 | BPB de validação | BPB de teste |
|---|---|---|---|---|
| Treino 1: vanilla otimizado | `runs/vanilla/final.pt` | `e0161334c4cfee5f1559cae2bbbd8a0cbe67faa239a49ef18b66eaf8d3a92d27` | 1,1871 | a liberar |

Treino 1: gerado por `configs/varredura_lr/peak_6.4e-3.toml` em `runs/peak_6.4e-3/`, de conteúdo idêntico ao da
`configs/vanilla.toml`. O BPB de validação é a linha `bpb` de `runs/vanilla/evaluate_val.txt`. O BPB de teste sai
quando o conjunto de teste for liberado; ele não tem o viés da escolha do `peak_lr` pela validação.

## 4. Desvios em relação ao livro e ao Apêndice D

- **Weight decay só nos tensores de 2+ dimensões** (`train.py:criar_otimizador`): matrizes e embeddings
  com decay, biases e scale/shift das LayerNorms sem (27 tensores / 11.403.264 parâmetros contra
  30 / 10.752). O Apêndice D decai tudo; o enunciado pede decay só nos pesos. Para os embeddings, a
  convenção segue o nanoGPT (decai); o minGPT não decai.
- **LR como função pura do passo** (`train.py:lr_no_passo`), com as fórmulas de `appendix_d.py:37-53`.
  O `peak_lr` vem da config, e não de `optimizer.param_groups`, que depois de carregar um checkpoint guarda
  o último LR aplicado.
- **Precisão mista** fp16 com `torch.autocast` e `GradScaler`, com `scaler.unscale_` antes do clip.
- **Clip** a partir de `warmup_steps`, como no Apêndice D (decidido em 2026-12-12; `>=`, como a versão atual
  do pacote; a impressa usava `>`). Antes disso, `clip_grad_norm_` é chamado com `max_norm=inf`, o que só mede
  a norma para o log.
- **Passo de treino como função** (`train.py:passo_treino`), com a ordem do Apêndice D, usada pelo `train.py` e
  pelo `benchmark.py`: uma só versão do passo.
- **Atenção com SDPA** (`gptbr/modelo.py:MultiHeadAttentionSDPA`, ligada por `atencao = "sdpa"`). O livro
  calcula os scores, aplica a máscara do buffer, a softmax e o dropout e multiplica por V em operações
  separadas; aqui `scaled_dot_product_attention(..., is_causal=True)` faz tudo num kernel, sem materializar a
  matriz de atenção. A classe tem as mesmas projeções do livro e não tem o buffer `mask`: o `state_dict` perde
  as chaves `att.mask`. O `construir_modelo` constrói sempre o `GPTModel` do livro e troca a atenção de cada
  bloco, criando a nova dentro de `torch.random.fork_rng` e copiando os pesos com `load_state_dict` estrito:
  os pesos iniciais e o estado do RNG são os mesmos com as duas atenções.
- **SDPA na T4 não é FlashAttention.** O backend Flash do SDPA é o FlashAttention-2, que exige sm80 ou mais; a
  T4 é sm75. Lá o SDPA usa o backend memory-efficient (a linha de Rabe & Staats, kernel do xFormers), que
  também faz o dropout. O `benchmark.py` grava em `backends_sdpa.txt` o que cada backend responde na GPU, e o
  `perfil_C2.txt` lista as ops e os kernels de atenção que de fato rodaram: com o memory-efficient,
  `aten::_scaled_dot_product_efficient_attention` e, por baixo dela, `aten::_efficient_attention_forward` e
  `aten::_efficient_attention_backward`, que lançam os kernels `fmha_cutlass*`. Em CPU, com dropout, o SDPA usa
  o backend math.
- **AdamW fused** (`train.py:criar_otimizador`, ligado por `adamw_fused = true`): o passo inteiro do AdamW num
  kernel, e o `scaler.step` deixa de chamar `.item()` a cada passo. Sem fused, o código passa `fused=None` (o
  padrão: foreach na CUDA), e não `fused=False`, que forçaria o for-loop.
- **`torch.compile` da função de perda** (`train.py:criar_calc_loss`, ligado por `compile = true`): compila a
  `calc_loss_batch` (forward + cross-entropy), e não o módulo. O Inductor funde também a cross-entropy sobre os
  logits de 64 × 256 × 16.000, e o `model` continua eager na validação, na geração e no checkpoint, sem o
  prefixo `_orig_mod.` no `state_dict`. Antes do compile, `torch._functorch.config.backward_pass_autocast =
  "off"`: o backward roda fora do autocast, como na receita AMP, e a doc de AMP 2.15 manda usar `"off"` nesse
  caso (a suposição errada "may lead to silent incorrectness"). O dropout compilado sorteia as máscaras de
  outro jeito: com e sem compile, as trajetórias não são iguais bit a bit.
- **Impressão digital do código** (`gptbr/ambiente.py:impressao_digital`): SHA-256 dos SHA-256 de
  `benchmark.py`, `comparar.py`, `evaluate.py`, `gptbr/*.py` e `train.py` (configs e notebook ficam fora),
  gravado no `ambiente.jsonl` de cada sessão e no `benchmark.csv`.
- **Validação** na val inteira, ponderada por token (soma ÷ tokens), em fp32, nos 10 pontos
  `k·total//10`. O livro avalia a cada `eval_freq` passos, com `eval_iter` lotes e média das médias.
- **train_loss do log**: média das losses dos passos de treino desde a linha anterior (modo train, com
  dropout, sob autocast), acumulada no device (`train.py`, laço de treino). O livro mede a train loss com
  `evaluate_model`, em eval, em `eval_iter` lotes do loader de treino; os números não são comparáveis.
- **Ordem dos lotes** por permutação explícita da semente (`gptbr/dados.py:permutacao`), e não por
  `shuffle=True`.
- **Amostras** gulosas dos 3 prompts fixos, só no fim do treino (o livro gera 1 prompt por época).
- **BPB** com os bytes exatos de cada token (`gptbr/metricas.py:tabela_bytes_por_token`), e não pelo
  `decode` do notebook do professor.
- **Checkpoint e retomada**, que o livro não tem.
- **Cronograma de LR** (decidido em 2026-12-12; o enunciado exige o mesmo nos 4 treinos): warmup de 5% (83 dos
  1.675 passos), `initial_lr = 3e-5` e `min_lr = 1e-6` (padrões de `appendix_d.py:25`), clip a partir do fim
  do warmup. O notebook do Apêndice D usa warmup de 20%, `initial_lr = 1e-5` e `min_lr = 1e-5`. Também
  decididos: `log_every = 10`, `ckpt_every = 500` e log em CSV (o enunciado aceita CSV).
- **`peak_lr = 6.4e-3`** (`configs/vanilla.toml`), escolhido pela varredura da seção 8 (decisão do usuário em
  2026-12-14). Vale para os 4 treinos. O treino de referência do professor usava 4e-4 constante.

## 5. Origem e licença do código copiado

- `gptbr/modelo.py`: `MultiHeadAttention` (`pkg/llms_from_scratch/ch03.py`, linhas 98-151) e `LayerNorm`,
  `GELU`, `FeedForward`, `TransformerBlock`, `GPTModel` e `generate_text_simple` (`ch04.py`, linhas
  11-104 e 107-130), copiados sem mudança de rasbt/LLMs-from-scratch (commit a661ecd, versão 1.0.20 do
  pacote). Licença Apache-2.0: o texto está em `LICENSE-LLMs-from-scratch.txt`, e o cabeçalho do arquivo
  mantém o aviso de copyright e lista as modificações.
- `gptbr/modelo.py:MultiHeadAttentionSDPA` é derivada da `MultiHeadAttention` do livro: as mesmas projeções e
  o mesmo reshape, com o núcleo trocado por `scaled_dot_product_attention` (código novo, abaixo da marca
  "Código novo (Atividade 1)").
- `train.py:lr_no_passo` reescreve como função as fórmulas de `pkg/llms_from_scratch/appendix_d.py:37-53`, e
  `train.py:calc_loss_batch` é o `calc_loss_batch` do cap. 5 sem o `.to(device)`.
- `gptbr/dados.py` reaproveita do notebook do professor (`atividade1_inicio.ipynb`) o `TokenizadorUFCG`
  (célula `3ff2e2a2`), a pré-tokenização (`27d7fdc6`) e o `GPTDatasetTokens` (`6c7f593b`).
  `tests/test_dados.py` copia da célula `6c7f593b` o `GPTDatasetV1` do livro.

## 6. Como entregar os checkpoints

O `.gitignore` exclui `*.pt`. O `final.pt` do vanilla tem ~46 MB, abaixo do limite de 100 MB por arquivo do
GitHub. Duas opções:

1. copiar o `final.pt` para `runs/<nome>/` e versioná-lo com `git add -f runs/<nome>/final.pt`;
2. anexá-lo a um Release do GitHub.

Em qualquer caso, registre o SHA-256 na tabela da seção 3 antes do prazo e confira com
`sha256sum -c final.sha256` na pasta do checkpoint. O `train.py` nunca sobrescreve um `final.pt` existente.

## 7. Antes de versionar um treino

Copie de `<saída>/runs/<nome>/` para `runs/<nome>/` do repositório: `log.csv`, `ambiente.jsonl`,
`parametros.json`, `amostras.txt` e `final.sha256`. Os checkpoints de retomada (`ckpt/`) ficam de fora. No
Colab esses arquivos ficam no Drive; no Kaggle, no *Output*. A última célula do notebook os lista e confere
o hash.

## 8. Treino 1: otimizações, benchmark e varredura de `peak_lr`

**Pipeline otimizado.** A `configs/vanilla.toml` liga as quatro otimizações exigidas pelo enunciado (p. 3):
`amp = true` (autocast fp16 + `GradScaler`; a T4 não tem bf16 nativo), `atencao = "sdpa"`, `adamw_fused = true`
e `compile = true`. É o padrão de todos os treinos. As configs de teste ligam as mesmas, exceto a
`teste_cpu.toml`, que fica sem compile: em CPU com mais de uma thread, o backward compilado do embedding soma
com `atomic_add` num laço OpenMP, e o treino deixa de ser reprodutível bit a bit, que é o que o
`tests/retomada.py` exige. O compile em CPU fica coberto pelos testes e pelo C4 do benchmark em CPU.

**Benchmark** (`benchmark.py`). Cinco configurações cumulativas e a C0 repetida no fim, para medir a deriva da
GPU: C0 (fp32, atenção do livro, AdamW sem fused, sem compile), C1 (+ AMP fp16 com GradScaler), C2 (+ SDPA),
C3 (+ AdamW fused) e C4 (+ `torch.compile`). Cada uma roda num processo próprio, com um cache do Inductor novo
e vazio (o tempo de compilação relatado é o real), os mesmos lotes (o início da permutação da semente), a
mesma inicialização e o mesmo cronograma de LR do treino. Em cada processo, nesta ordem: `--aquecimento`
passos fora da janela (o 1º, que inclui a compilação, é cronometrado à parte); `reset_peak_memory_stats`;
`--passos` passos medidos entre `synchronize` + `perf_counter`, sem validação, checkpoint, geração nem `.item()`;
a memória de pico (`max_memory_allocated` e `max_memory_reserved`), a loss média da janela (sanidade: as
máscaras de dropout diferem entre as configurações) e o `nvidia-smi` (clock do SM, clock máximo, temperatura e
potência, antes e depois da janela); com `--perfil`, 10 passos sob o `torch.profiler`, com o tempo próprio na
GPU por categoria de kernel (GEMM, atenção, cross-entropy, otimizador, elementwise), as sincronizações
(`aten::item`, `cudaStreamSynchronize`), as ops e kernels de atenção e a tabela `key_averages()` inteira; e,
só no C4 e por último, a conferência do compile (NaN reprova): com o mesmo lote
e os mesmos pesos, sem dropout, sob autocast fp16 e com o backward fora dele, |Δloss| ≤ 1e-3 e, em cada tensor,
‖g_comp − g_eager‖ / ‖g_eager‖ ≤ 1e-2. No fim, a sonda dos backends do SDPA testa FLASH, EFFICIENT, CUDNN e
MATH no caso de treino (fp16, dropout 0,1, backward) e no de validação (fp32, sem dropout). Se o clock do SM cair
mais de ~10% entre o C0 e o C4, o mesmo benchmark roda de novo em `runs/benchmark_2/`, e só contam os ganhos que
se repetem nas duas passadas. Na 1ª passada, o clock caiu de ~1.300 MHz no C0 para ~650 MHz no C4.

**Varredura de `peak_lr`** (decidida em 2026-12-12). Quatro treinos completos, com 4e-4, 8e-4, 1,6e-3 e 3,2e-3,
de configs iguais à `vanilla.toml` exceto o `peak_lr` (`configs/varredura_lr/`; um teste confere). O critério,
pré-registrado em `hipoteses/etapa1.md` antes da rodada: a menor `val_loss` no passo final; uma execução com
NaN, divergência ou loss subindo no fim fica fora; se as duas melhores diferirem menos de 0,01, fica o menor
`peak_lr`. Se o melhor cair na ponta da grade, entra mais um ponto antes da escolha. Foi o que aconteceu: o
3,2e-3 venceu, e o adendo 1 (`hipoteses/etapa1-adendo1.md`; decisão do usuário em 2026-12-14) acrescentou dois
pontos de uma vez, 6,4e-3 e 1,28e-2, para a escolha não depender de uma 3ª ida à GPU. O 6,4e-3 venceu, dentro da
grade (val_loss final 4,1155, contra 4,1721 do 1,28e-2 e 4,1811 do 3,2e-3), e o usuário o escolheu em
2026-12-14. A execução `runs/peak_6.4e-3/` é o Treino 1 oficial, e a `vanilla.toml` passou a ser idêntica à
config dela. O LR é ajustado só no vanilla e vale
para os 4 treinos: isso favorece o vanilla nas comparações e vai para as limitações do artigo. De cada pasta
`runs/peak_<valor>/` são versionados também os `evaluate_val.txt` (o BPB de validação do `final.pt`).

## 9. Checkpoint da semana 1

**Treino 1 oficial: vanilla com treino otimizado.** É a execução `runs/peak_6.4e-3/` da varredura (seção 8),
copiada para `runs/vanilla/`. A config dela, `configs/varredura_lr/peak_6.4e-3.toml`, tem o mesmo conteúdo da
`configs/vanilla.toml`: o `diferencas_config` entre a config salva no `final.pt` e a `vanilla.toml` sai vazio. O
treino teve uma só sessão, numa Tesla T4 do Colab (Python 3.13.18, torch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0),
com a impressão digital do código `9f90b4e1…7e9f` (`runs/vanilla/ambiente.jsonl`). Foi uma época: 1.675 passos
de 64 × 256 tokens.

![Treino 1: loss de treino e de validação, LR e norma do gradiente contra os tokens](runs/vanilla/curvas.png)

A figura da varredura inteira é a `runs/varredura_lr/curvas.png`.

**Números**, cada um com a origem:

| Número | Valor | Origem |
|---|---|---|
| val_loss final | 4,1155 | `runs/vanilla/log.csv`, última linha, coluna `val_loss` |
| perplexidade final | 61,28 | `runs/vanilla/log.csv`, última linha, coluna `val_ppl` |
| BPB de validação final | 1,1871 | `runs/vanilla/log.csv`, última linha, coluna `val_bpb` (igual à linha `bpb` de `runs/vanilla/evaluate_val.txt`) |
| parâmetros (totais = ativos por token) | 11.414.016 | `runs/vanilla/parametros.json`, chaves `totais` e `ativos_por_token` |
| parâmetros sem embeddings | 7.252.480 | `runs/vanilla/parametros.json`, chave `sem_embeddings` |
| tokens/s (mediana) | 213.840 | mediana da coluna `tokens_s` de `runs/vanilla/log.csv` (tabela do `comparar.py`); só os passos de treino |
| memória de pico (alocada) | 2,17 GiB | `runs/vanilla/log.csv`, última linha, coluna `mem_pico_GiB` (o pico vem da 1ª validação, em fp32; até o passo 160, a coluna fica em 1,47 GiB) |
| tempo de parede | 273 s | `runs/vanilla/log.csv`, última linha, coluna `tempo_s` (a sessão inteira, com compilação e as 10 validações) |
| tokens de treino | 27.443.200 | `runs/vanilla/log.csv`, última linha, coluna `tokens` |
| SHA-256 do `final.pt` | `e0161334…2d27` | `runs/vanilla/final.sha256` (`sha256sum -c final.sha256` dá `final.pt: OK`) |

As execuções da 1ª ida à GPU levaram ~236 s, com ~230 mil tokens/s. Esta, da 2ª ida, rodou numa GPU mais lenta,
com o mesmo código.

**Amostras** gulosas dos 3 prompts fixos (`runs/vanilla/amostras.txt`):

```
--- Nos últimos anos,
Nos últimos anos, a maioria das vezes, a maioria das vezes, a maioria das vezes, a maioria das vezes, a maioria das vezes, a maioria das vezes, a maioria das vezes, a maioria das vezes, a maioria das vezes, a maioria das vezes,

--- Este trabalho tem como objetivo
Este trabalho tem como objetivo geral analisar a relação entre o processo de formação e a formação de professores e alunos.

1.1 Objetivos específicos

1.1.1 Objetivo Geral

1.1.1 Objetivo Geral

1.1.1.

--- No contexto brasileiro,
No contexto brasileiro, a partir da década de 1970, a partir de uma análise de dados, a fim de analisar a relação entre o tema e a importância da pesquisa.

A pesquisa se justifica pela necessidade de se compreender a importância da pesquisa, pois, a pesquisa
```

A decodificação gulosa entra em laços de repetição. Temperatura, top-k e top-p ficam para outra etapa.

**Benchmark** (seção 8). Os números vêm de `runs/benchmark/benchmark.csv` (1ª passada) e
`runs/benchmark_2/benchmark.csv` (2ª passada), colunas `tokens_s`, `ms_passo`, `mem_alocada_GiB`,
`mem_reservada_GiB` e `primeiro_passo_s`. Em cada célula, 1ª / 2ª passada:

| Config | O que muda | tokens/s | × C0 | × anterior | ms/passo | alocada / reservada (GiB) | 1º passo (s) |
|---|---|---|---|---|---|---|---|
| C0 | fp32, atenção do livro, AdamW foreach | 49.910 / 47.595 | 1 / 1 | — | 328,3 / 344,2 | 5,74 / 6,71 | 1,2 / 1,3 |
| C1 | + AMP fp16 com GradScaler | 84.873 / 83.649 | 1,70 / 1,76 | 1,70 / 1,76 | 193,0 / 195,9 | 4,76 / 6,25 | 0,7 / 0,9 |
| C2 | + SDPA | 98.522 / 96.003 | 1,97 / 2,02 | 1,16 / 1,15 | 166,3 / 170,7 | 4,32 / 5,79 | 1,1 / 1,1 |
| C3 | + AdamW fused | 100.683 / 98.548 | 2,02 / 2,07 | 1,02 / 1,03 | 162,7 / 166,3 | 4,32 / 5,78 | 0,6 / 0,6 |
| C4 | + `torch.compile` | 232.391 / 207.182 | 4,66 / 4,35 | 2,31 / 2,10 | 70,5 / 79,1 | 1,47 / 1,93 | 31,5 / 32,8 |
| C0_fim | a C0 de novo, no fim | 46.880 / 44.861 | 0,94 / 0,94 | — | 349,5 / 365,2 | 5,74 / 6,71 | 0,8 / 1,0 |

- A memória é a mesma nas duas passadas.
- Só contam os ganhos que se repetem nas duas passadas e passam da deriva entre os dois C0 (−6,1% e −5,7%): o AMP,
  o SDPA e o `torch.compile`.
- O ganho do AdamW fused (1,02× e 1,03×) fica abaixo da deriva e é inconclusivo. O fused fica no pipeline, pela
  decisão de 2026-12-12.
- O SDPA roda no backend memory-efficient: o perfil mostra `fmha_cutlassF_f16_aligned_64x64_rf_sm75` e
  `fmha_cutlassB_f16_aligned_64x64_k64_dropout_sm75` (`runs/benchmark/perfil_C2.txt`), e o Flash e o cuDNN exigem
  sm80+ (`runs/benchmark/backends_sdpa.txt`).
- No C4, os mesmos kernels de GEMM e de atenção levaram 1,4–1,5× o tempo do C3, sinal de clock do SM mais baixo,
  então o ganho do compile está subestimado. O 1º passo do C4 inclui ~31 s de compilação.

**Comparação com o treino de referência do professor.** O 4,90 de val_loss do treino de referência do notebook do
professor não é comparável com o 4,1155 daqui. Aquele número vem dos 5 primeiros lotes da validação (5,2% dela),
com LR constante de 4e-4; o daqui vem da validação inteira, com warmup e cosseno.

**Viés de seleção.** O `peak_lr` foi escolhido pela val_loss, então o BPB de validação do Treino 1 é um pouco
otimista. O BPB de teste, quando o conjunto de teste for liberado, mede sem esse viés. O LR foi ajustado só no
vanilla e vale para os 4 treinos.

**Treino 4.** Uma modificação do treino 4 fora de RoPE, GQA e RMSNorm + SwiGLU precisa da aprovação do professor
até este checkpoint.
