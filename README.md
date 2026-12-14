# Atividade 1 — GPT-2 do zero em português (trilha de pós-graduação)

GPT-2 do livro *Build a Large Language Model (From Scratch)* (Raschka), treinado no corpus de introduções
de trabalhos acadêmicos da UFCG, com o loop do Apêndice D, precisão mista, checkpoint com retomada exata
e avaliação em bits por byte (BPB).

Estado: **Etapa 1** (treino 1, vanilla com treino otimizado) feita em 2026-12-14; o checkpoint da semana 1 está na
seção 9. Há o vanilla com as
quatro otimizações exigidas (AMP fp16 com GradScaler, SDPA, AdamW fused e `torch.compile`) ligadas pela config,
o `benchmark.py` (tokens/s e memória de pico antes e depois), a varredura de `peak_lr`, o `comparar.py`, o
treino com retomada, o `evaluate.py`, os testes e o notebook do Colab. **Etapa 2** (treinos 2 e 3, Mixture of
Experts): treinada na T4 em 2026-12-14, com as hipóteses pré-registradas em `hipoteses/etapa2.md`; os resultados
estão na seção 10 e em `artigo/resultados.md`. **Treino 4** (RoPE no lugar do embedding posicional aprendido):
treinado na T4 em 2026-12-14, com a hipótese pré-registrada em `hipoteses/treino4.md`; os resultados e a extrapolação
estão na seção 11 e em `artigo/resultados.md`.

**Artigo** (modelo SBC): `artigo/artigo.pdf`, exportado do `artigo/artigo.docx` revisado no Google Docs. O
`artigo/artigo.tex` e o `artigo/referencias.bib` são a versão LaTeX do texto, sem os ajustes finais feitos no Google
Docs. As figuras saem de `python artigo/figuras.py` (seção 2).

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

Versões testadas localmente: Python 3.14.4, torch 2.15.0+cpu, tokenizers 0.23.3, numpy 2.5.5, pytest 9.2.0,
pandas 3.1.2 e pyarrow 26.0.1 (o `analisar_moe.py` lê o `val.parquet`). O `requirements.txt` não traz o torch nem
fixa versões dos pacotes que o Colab já traz.

**Corpus.** Fica fora do repositório. Localmente, em `../corpus/corpus_ufcg_introducoes_alunos/`, com
`train.txt`, `val.txt` e `tokenizer_16k/`. No Colab, o notebook baixa o zip do professor e o extrai em
`/content/corpus`.

**Colab.** O notebook `notebooks/atividade1_colab.ipynb` roda os experimentos em ordem, numa T4: ambiente,
testes, Treino 1 (benchmark e checkpoint já versionados, sem treinar de novo), treinos 2 e 3 (MoE), com a ablação e o
vanilla da mesma sessão, treino 4 (RoPE), BPB na validação, extrapolação, análise dos especialistas, curvas e o zip das saídas. Cada
treino é um comando da seção 2. A saída vai para o Drive (`MyDrive/Atividade1_checkpoints`), e rodar uma célula
de novo só faz o que falta. O torch precisa ser o 2.9 ou mais novo (opção `backward_pass_autocast`, seção 4).

**Mesma plataforma.** O benchmark e todos os treinos rodam na mesma plataforma, a T4 do Colab: os tokens/s e a
memória de pico do vanilla são comparados com os dos MoE, e números de GPUs diferentes não se comparam.

## 2. Um comando por experimento

Todos os comandos rodam da raiz do repositório. `<corpus>` é a pasta do corpus; `<saída>` é a pasta do Drive
(`/content/drive/MyDrive/Atividade1_checkpoints` no Colab).

| O quê | Comando |
|---|---|
| Testes (CPU) | `python -m pytest` (com `CORPUS_DIR=<corpus>` se o corpus não estiver no lugar padrão) |
| Teste de retomada (CPU, igualdade exata) | `python tests/retomada.py --config configs/teste_cpu.toml --corpus <corpus> --cache-dir cache > runs/retomada_cpu/vanilla.txt 2>&1` |
| Teste de retomada (GPU) | `mkdir -p <saída>/runs/retomada_gpu && python -u tests/retomada.py --config configs/teste_gpu.toml --corpus <corpus> --cache-dir /tmp/cache_retomada --dispositivo cuda 2>&1 \| tee <saída>/runs/retomada_gpu/saida.txt` |
| Benchmark das otimizações (GPU; na 2ª passada, `--out <saída>/runs/benchmark_2`) | `python benchmark.py --config configs/vanilla.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/benchmark --perfil` |
| Treino 1: varredura de `peak_lr`, um treino por valor (`4e-4`, `8e-4`, `1.6e-3`, `3.2e-3` e, do adendo 1, `6.4e-3` e `1.28e-2`) | `python train.py --config configs/varredura_lr/peak_<valor>.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/peak_<valor> --resume` |
| Treino 1: vanilla (config final; o `runs/vanilla/` versionado é a cópia de `runs/peak_6.4e-3/`, da linha acima, seção 9) | `python train.py --config configs/vanilla.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/vanilla --resume` |
| Teste de retomada com MoE (CPU, igualdade exata, também do `moe.csv`) | `python tests/retomada.py --config configs/teste_cpu_moe.toml --corpus <corpus> --cache-dir cache > runs/retomada_cpu/moe.txt 2>&1` |
| Treino 2: MoE com os mesmos parâmetros ativos | `python train.py --config configs/moe_ativos.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/moe_ativos --resume` |
| Treino 3: MoE com os mesmos parâmetros totais | `python train.py --config configs/moe_totais.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/moe_totais --resume` |
| Ablação: treino 3 sem a loss de balanceamento | `python train.py --config configs/moe_totais_sem_aux.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/moe_totais_sem_aux --resume` |
| LR de reserva (só se o treino 2 ou o 3 divergir; seção 10) | `python train.py --config configs/moe_<ativos\|totais>_lr<3.2e-3\|1.6e-3>.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/moe_<ativos\|totais>_lr<valor> --resume` |
| Vanilla da mesma sessão dos MoE (custo e variação entre execuções) | `python train.py --config configs/vanilla.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/vanilla_etapa2 --resume` |
| Treino 4: RoPE no lugar do embedding posicional aprendido | `python train.py --config configs/rope.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/rope --resume` |
| BPB de um checkpoint (os que só estão no Drive: `--ckpt <saída>/runs/<nome>/final.pt`) | `python evaluate.py --ckpt runs/vanilla/final.pt --arquivo <corpus>/val.txt --tokenizer <corpus>/tokenizer_16k/tokenizer.json` |
| Extrapolação do RoPE: BPB em janelas de `<N>` = 256, 512 e 1024 tokens, um comando por valor | `python evaluate.py --ckpt <saída>/runs/rope/final.pt --arquivo <corpus>/val.txt --tokenizer <corpus>/tokenizer_16k/tokenizer.json --contexto <N> > <saída>/runs/rope/evaluate_val_ctx<N>.txt` |
| Dump do roteamento de um MoE na validação | `python analisar_moe.py dump --ckpt <saída>/runs/<nome>/final.pt --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/<nome>` |
| Utilização e especialização dos especialistas | `python analisar_moe.py analisar --run runs/<nome> --data-dir <corpus> --cache-dir cache` |
| Curvas e tabela de várias execuções | `python comparar.py runs/peak_4e-4 runs/peak_8e-4 runs/peak_1.6e-3 runs/peak_3.2e-3 runs/peak_6.4e-3 runs/peak_1.28e-2 --saida runs/varredura_lr/curvas` |
| Curvas e tabela dos treinos | `python comparar.py runs/vanilla runs/vanilla_etapa2 runs/moe_ativos runs/moe_totais runs/moe_totais_sem_aux runs/rope --saida runs/comparacao/curvas` |
| Curvas do Treino 1 (`runs/vanilla/curvas.png`) | `python comparar.py runs/vanilla --saida runs/vanilla/curvas` |
| Figuras do artigo (`artigo/figuras/`) | `python artigo/figuras.py` |
| Conferência compile × eager dos MoE (GPU; `runs/conferencia_etapa2.txt`) | o programa `CONFERENCIA` da célula `e2-02-co` de `git show 5067aaa:notebooks/atividade1_colab.ipynb`, com os argumentos `<saída>/runs/conferencia_etapa2.txt <corpus> <saída>/cache moe_ativos moe_totais moe_totais_sem_aux` |
| Diagnóstico dessa conferência (GPU; `runs/conferencia_etapa2_diagnostico.txt`, citado nas Limitações do artigo) | `python diagnostico_conferencia.py cuda <saída>/runs/conferencia_etapa2_diagnostico.txt <corpus> <saída>/cache vanilla moe_ativos moe_totais` |
| Impressão digital do código | `LC_ALL=C sha256sum analisar_moe.py benchmark.py comparar.py evaluate.py gptbr/*.py train.py \| sha256sum` |

Com `--resume`, o mesmo comando inicia o treino (se não há checkpoint) ou o retoma do checkpoint mais
recente. Sem `--resume`, uma saída que já tem `log.csv` ou checkpoint faz o treino abortar sem tocar em
nada. O `train.py` grava em `<saída>/runs/<nome>/`:

- `log.csv`: uma linha a cada `log_every` passos, nos 10 pontos de validação e no último passo (passo,
  tokens, lr, train_loss, val_loss, val_ppl, val_bpb, grad_norm, escala_amp, tokens_s, mem_pico_GiB, tempo_s); nos
  MoE, a `train_loss` e a `val_loss` são só a cross-entropy, sem a loss auxiliar, para comparar com o vanilla;
- `moe.csv` (só nos MoE): uma linha por linha do `log.csv`, com `passo`, `tokens`, a `aux` média do intervalo (por
  camada; 1 com carga e roteador balanceados) e, por camada `c<l>`, a carga da 1ª escolha de cada especialista no
  intervalo (`f<i>`), a entropia normalizada da carga, o CV, a razão máx/média e o número de especialistas com
  f_i < 0,01 (`abaixo`); nas linhas dos pontos de validação, as mesmas estatísticas no val (`val_c<l>_...`), as
  contagens das k escolhas (`carga<i>`), a entropia média do roteador por token e o peso médio da 1ª escolha. O
  texto do `moe.csv` vai no checkpoint e é regravado na retomada, como o do `log.csv`;
- `ambiente.jsonl`: uma linha por sessão (passo inicial, checkpoint usado, SHA-256 da permutação dos lotes,
  versões de Python, torch, CUDA, Triton e tokenizers, GPU, threads, data e a impressão digital do código, que o
  `train.py` também imprime);
- `parametros.json`: parâmetros totais e ativos por token, com e sem embeddings, só do FFN (`ffn_totais`,
  `ffn_ativos`; no MoE, com o roteador), os FLOPs por token do forward teóricos e executados
  (`flops_por_token_teoricos`, `flops_por_token_executados`; seção 10) e a divisão com e sem weight decay;
- `ckpt/ckpt_<passo>.pt`: os 2 checkpoints de retomada mais recentes;
- `final.pt`, `final.sha256` e `amostras.txt`: pesos finais, hash e amostras gulosas dos 3 prompts fixos.

Uma `train_loss` não finita encerra o treino: a linha dela fica no `log.csv` (e no `moe.csv`), e nenhum checkpoint é
gravado depois dela.

O `evaluate.py` imprime loss, perplexidade, BPB, os tokens e bytes avaliados e o SHA-256 do checkpoint, e
aborta se o `tokenizer.json` não for o do treino. Ele constrói o modelo pela config salva no checkpoint, com
a atenção do livro ou a SDPA. Com `--contexto N`, as janelas têm N tokens, e o lote cai na mesma proporção, para
manter os 64 × 256 tokens por lote do treino (32 janelas de 512, 16 de 1024). Só o modelo com RoPE roda acima de
256: os outros têm só 256 posições no `pos_emb`. No val, as janelas de 256, 512 e 1024 cobrem os mesmos 1.575.936
tokens; muda só o contexto que cada token vê.

O `benchmark.py` grava em `<saída>/runs/benchmark/`: `benchmark.csv` (uma linha por configuração, sobrescrito a
cada execução), `perfil_<config>.txt` (com `--perfil`) e `backends_sdpa.txt` (seção 8). O `comparar.py` lê o
`log.csv` e o `parametros.json` de cada pasta, grava `<prefixo>.png` (loss de treino e de validação, LR e norma do
gradiente contra os tokens) e imprime uma tabela em markdown com a val_loss, a perplexidade e o BPB finais, a menor
val_loss, a mediana dos tokens/s (a 1ª linha de cada sessão inclui a compilação), duas memórias de pico, o
`tempo_s`, os parâmetros totais, ativos e só do FFN e os FLOPs por token teóricos e executados. O pico do treino é
o `mem_pico_GiB` da última linha antes do 1º ponto de validação (passo 160; 1,466 GiB no vanilla); o pico da
execução é o máximo da coluna (2,174 GiB no vanilla, por causa da validação em fp32). Uma pasta sem
`parametros.json`, ou com o formato da Etapa 1 (`runs/vanilla/`, `runs/peak_*/`, sem as contagens do FFN e os
FLOPs), sai com "—" no que falta.

O `analisar_moe.py dump` grava em `<saída>/runs/<nome>/roteamento_val.npz` o top-k de cada camada (uint8) e o peso
da 1ª escolha (fp16) de cada posição de entrada da validação, com o modelo final em fp32 e as janelas e o lote do
`train.py`. O `analisar_moe.py analisar` grava em `runs/<nome>/analise/` as tabelas (`analise.md`), a figura da
utilização ao longo do treino (`utilizacao.png`) e os números (`analise.json`), pelos critérios pré-registrados em
`hipoteses/etapa2.md` (seção 10).

## 3. Checkpoints finais

| Experimento | Arquivo | SHA-256 | BPB de validação | BPB de teste |
|---|---|---|---|---|
| Treino 1: vanilla otimizado | `runs/vanilla/final.pt` | `e0161334c4cfee5f1559cae2bbbd8a0cbe67faa239a49ef18b66eaf8d3a92d27` | 1,1871 | a liberar |
| Treino 2: MoE, mesmos parâmetros ativos | `runs/moe_ativos/final.pt` | `ffe69de94f1d6134ac744989a9aabf23bd860e648fe7eb34d8aa194bfa1e75a6` | 1,1836 | a liberar |
| Treino 3: MoE, mesmos parâmetros totais (melhor MoE) | `runs/moe_totais/final.pt` | `466626611307763e4aae403b2420ad7408d9e68fe13654fcfb0b5ff102191221` | 1,1830 | a liberar |
| Ablação: treino 3 sem a loss de balanceamento | `runs/moe_totais_sem_aux/final.pt` | `86cb23b3d0584e44d363920464cdbb941a04732e0fc95d3792ea543b22d53eef` | 1,1879 | — |
| Vanilla da mesma sessão dos MoE (custo e variação entre execuções) | `runs/vanilla_etapa2/final.pt` | `a29df01f3e8f8c5316828abc483b4eda999539ff8b190b847c9c3bcdbe73937b` | 1,1837 | — |
| Treino 4: RoPE (melhor modelo) | `runs/rope/final.pt` | `7b709f8db181dea6f46779c8bf56890ad6c15d9f49782cd9592ab6de105be67e` | 1,1164 | a liberar |
| LR de reserva (só se o treino 2 ou o 3 divergir) | — | não rodou: nenhum treino divergiu | — | — |

Treino 1: gerado por `configs/varredura_lr/peak_6.4e-3.toml` em `runs/peak_6.4e-3/`, de conteúdo idêntico ao da
`configs/vanilla.toml`. O BPB de validação é a linha `bpb` de `runs/vanilla/evaluate_val.txt`. O BPB de teste sai
quando o conjunto de teste for liberado; ele não tem o viés da escolha do `peak_lr` pela validação.

Treinos 2 e 3, ablação e vanilla da mesma sessão: 1ª rodada de 2026-12-14 no Colab; treino 4: 2ª rodada, no mesmo dia.
O BPB de validação é a linha `bpb` do `evaluate_val.txt` de cada pasta. O repositório guarda o `final.pt` do vanilla, o
do treino 3 (o melhor MoE) e o do treino 4 (o menor BPB de validação). Os outros ficam no Drive, em
`MyDrive/Atividade1_checkpoints/runs/<nome>/final.pt`, e se conferem com o `final.sha256` versionado na pasta de cada um.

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
  `analisar_moe.py`, `benchmark.py`, `comparar.py`, `evaluate.py`, `gptbr/*.py` e `train.py` (configs e notebook
  ficam fora), gravado no `ambiente.jsonl` de cada sessão e no `benchmark.csv`. O `analisar_moe.py` entrou na
  Etapa 2.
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

**Desvios da Etapa 2 (MoE)**, em relação ao Switch Transformer, ao GShard, ao ST-MoE, ao Mixtral e ao Qwen3 e ao
código do livro (`ch04/07_moe`, `qwen3.py`); a camada é `gptbr/modelo.py:MoEFeedForward`:
- **Especialistas GELU com bias**, iguais ao `FeedForward` do livro (Linear, GELU do livro, Linear) com outra dimensão
  oculta, em vez dos especialistas SwiGLU sem bias do código do livro e do Qwen3: assim o MoE muda só o roteamento.
- **Despacho denso** (decisão do usuário em 2026-12-14): os E = 8 especialistas calculam todos os T tokens, e a saída
  junta só as k = 2 saídas escolhidas por `gather`, sem multiplicar as outras por zero (0 × inf = NaN). Formas
  estáticas: o `torch.compile` pega a função inteira. Os artigos e o código do livro despacham só os tokens de cada
  especialista. O treino 3 executa os FLOPs do vanilla; o treino 2 executa 1,81× (28.131.328 contra 15.532.032 FLOPs
  de forward por token), com os mesmos parâmetros ativos: "mesmo custo por token" vale no custo teórico, e não no
  executado.
- **f da loss auxiliar pela 1ª escolha** (decisão do usuário em 2026-12-14): aux = E · Σ_i f_i · P_i por camada, com
  f_i = (tokens cuja 1ª escolha é i)/T, sem gradiente, e P_i = média da softmax completa do roteador. É o c_e do
  GShard (Alg. 1) e o f do Switch (Eq. 5) com k = 1; não é desvio. A HF (Mixtral, Qwen3) conta as k escolhas, com
  Σf = k e as camadas juntas.
- **Sem router z-loss** (decisão do usuário em 2026-12-14): fiel ao enunciado e ao Switch; o ST-MoE usa
  c_z = 1e-3.
- **Sem capacidade (dropless)**: nenhum token é descartado; o Switch e o GShard limitam os tokens por especialista
  (capacidade do Switch, Eq. 3: 16.384/8 × 1,25 = 2.560) e descartam o excesso.
- **Top-2 com os pesos renormalizados** (GShard, Mixtral, Qwen3 com `norm_topk_prob`), em vez do top-1 do Switch, que
  usa a probabilidade p_i(x) sem renormalizar.
- **Sem o roteamento aleatório do 2º especialista do GShard** (Alg. 1, linhas 17 e 19: lá, o 2º recebe o token só com
  probabilidade 2 · g2): aqui os 2 escolhidos sempre recebem o token, como no Mixtral e no Qwen3.
- **Sem ruído (jitter) no roteador**: o forward do MoE não consome o RNG. As máscaras de dropout seguem a mesma
  sequência do vanilla só quando valem quatro condições: o mesmo estado inicial do RNG (o `fork_rng` da troca), o
  mesmo modo de execução (eager com eager, compile com compile), nenhuma operação aleatória no MoE e os mesmos dropouts
  na mesma ordem. Isso foi conferido em CPU, em fp32 (`tests/test_moe.py`), mas não na T4. Sob AMP há mais uma
  diferença: a saída do MoE sai em fp32 (os pesos do roteador, em fp32, vezes as saídas fp16 dos especialistas), e a do
  `FeedForward` do vanilla, em fp16. O dropout que vem depois do FFN depende da dtype da entrada (o compilado compara
  o sorteio com p arredondado para fp16 quando a entrada é fp16), então, na T4, as máscaras desse dropout podem
  diferir das do vanilla mesmo com as quatro condições.
- **Inicialização padrão do `nn.Linear`** no roteador e nos especialistas; o Switch (§2.4) reduz a escala da
  inicialização em 10×.
- **Weight decay no peso do roteador**, pela regra de dimensão ≥ 2 (seção 4, acima); nenhum bias decai.
- **aux somada nas 4 camadas**, com α = 0,01 por camada (o valor do Switch): loss = ce + α · Σ_camadas aux.
- **Troca do `ff` com `fork_rng`**: o `construir_modelo` constrói o `GPTModel` do livro e troca o `FeedForward` de
  cada bloco dentro de um só `torch.random.fork_rng`. Embeddings, atenção e cabeça começam com os pesos do vanilla
  da mesma seed, cada camada MoE sorteia pesos próprios, e o RNG termina no mesmo estado do vanilla.
- O **roteador em fp32**, com o autocast desligado, é fiel ao Switch ("selective precision") e só desvia do código
  do livro, que calcula o roteador na precisão do resto.

## 5. Origem e licença do código copiado

- `gptbr/modelo.py`: `MultiHeadAttention` (`pkg/llms_from_scratch/ch03.py`, linhas 98-151) e `LayerNorm`,
  `GELU`, `FeedForward`, `TransformerBlock`, `GPTModel` e `generate_text_simple` (`ch04.py`, linhas
  11-104 e 107-130), copiados sem mudança de rasbt/LLMs-from-scratch (commit a661ecd, versão 1.0.20 do
  pacote). Licença Apache-2.0: o texto está em `LICENSE-LLMs-from-scratch.txt`, e o cabeçalho do arquivo
  mantém o aviso de copyright e lista as modificações.
- `gptbr/modelo.py:MultiHeadAttentionSDPA` é derivada da `MultiHeadAttention` do livro: as mesmas projeções e
  o mesmo reshape, com o núcleo trocado por `scaled_dot_product_attention` (código novo, abaixo da marca
  "Código novo (Atividade 1)").
- `gptbr/modelo.py`: `compute_rope_params` e `apply_rope`, copiados sem mudança de `pkg/llms_from_scratch/qwen3.py`,
  linhas 384-424 (no início da seção "Código novo"). Usam o layout de metades da Hugging Face: a dimensão j de cada
  cabeça forma par com a j + 32. O RoFormer (Su et al., 2021) e o Llama original juntam dimensões vizinhas
  (2j, 2j + 1). Os dois layouts são equivalentes, porque uma permutação fixa das saídas de `W_query` e `W_key`, que
  são aprendidos, leva um no outro. A `MultiHeadAttentionRoPE` (código novo) é a `MultiHeadAttentionSDPA` com o RoPE
  posto como na `MultiHeadAttention` de `ch05/07_gpt_to_llama/converting-gpt-to-llama2.ipynb` (célula `d81a441e`):
  cos e sin em buffers do módulo (aqui com `persistent=False`) e a rotação de keys e queries logo depois do
  transpose. O `GPTModelRoPE` (código novo) é o `GPTModel` sem o `pos_emb`, como o `Llama2Model` do mesmo notebook
  (célula `cf8240fe`), mas com o `drop_emb`.
- `train.py:lr_no_passo` reescreve como função as fórmulas de `pkg/llms_from_scratch/appendix_d.py:37-53`, e
  `train.py:calc_loss_batch` é o `calc_loss_batch` do cap. 5 sem o `.to(device)`.
- `gptbr/dados.py` reaproveita do notebook do professor (`atividade1_inicio.ipynb`) o `TokenizadorUFCG`
  (célula `3ff2e2a2`), a pré-tokenização (`27d7fdc6`) e o `GPTDatasetTokens` (`6c7f593b`).
  `tests/test_dados.py` copia da célula `6c7f593b` o `GPTDatasetV1` do livro.

## 6. Como entregar os checkpoints

O `.gitignore` exclui `*.pt`. Os `final.pt` do vanilla, do treino 3 e do treino 4 (~46 MB cada, abaixo do limite de
100 MB por arquivo do GitHub) estão versionados com `git add -f runs/<nome>/final.pt`; os outros ficam no Drive
(seção 3). O SHA-256 de cada um está na tabela da seção 3 e se confere com `sha256sum -c final.sha256` na pasta do
checkpoint. O `train.py` nunca sobrescreve um `final.pt` existente.

## 7. Antes de versionar um treino

Copie de `<saída>/runs/<nome>/` para `runs/<nome>/` do repositório: `log.csv`, `ambiente.jsonl`,
`parametros.json`, `amostras.txt` e `final.sha256` e, quando existirem, `moe.csv`, `evaluate_val*.txt`,
`roteamento_val.npz` e `analise/`. Os checkpoints de retomada (`ckpt/`) ficam de fora. No
Colab esses arquivos ficam no Drive. A última célula do notebook junta esses arquivos no `saidas.zip` e imprime
o SHA-256 de cada `final.pt`.

## 8. Treino 1: otimizações, benchmark e varredura de `peak_lr`

**Pipeline otimizado.** A `configs/vanilla.toml` liga as quatro otimizações exigidas pelo enunciado (p. 3):
`amp = true` (autocast fp16 + `GradScaler`; a T4 não tem bf16 nativo), `atencao = "sdpa"`, `adamw_fused = true`
e `compile = true`. É o padrão de todos os treinos. As configs de teste ligam as mesmas, exceto a
`teste_cpu.toml` e a `teste_cpu_moe.toml`, que ficam sem compile: em CPU com mais de uma thread, o backward compilado do embedding soma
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
pré-registrado em `hipoteses/etapa1.md` antes da rodada (gravado em 2026-12-12, segundo o próprio arquivo; o
repositório git só foi criado em 2026-12-14, depois da rodada): a menor `val_loss` no passo final; uma execução com
NaN, divergência ou loss subindo no fim fica fora; se as duas melhores diferirem menos de 0,01, fica o menor
`peak_lr`. Se o melhor cair na ponta da grade, entra mais um ponto antes da escolha. Foi o que aconteceu: o
3,2e-3 venceu, e o adendo 1 (`hipoteses/etapa1-adendo1.md`; decisão do usuário em 2026-12-14) acrescentou dois
pontos de uma vez, 6,4e-3 e 1,28e-2, para a escolha não depender de uma 3ª ida à GPU. O 6,4e-3 venceu, dentro da
grade (val_loss final 4,1155, contra 4,1721 do 1,28e-2 e 4,1811 do 3,2e-3), e o usuário o escolheu em
2026-12-14. A execução `runs/peak_6.4e-3/` é o Treino 1 oficial, e a `vanilla.toml` passou a ser idêntica à
config dela. O LR é ajustado só no vanilla e vale
para os 4 treinos: isso favorece o vanilla nas comparações e está no artigo (desvio v e Discussão). De cada pasta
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

As execuções da 1ª ida à GPU (`peak_4e-4` a `peak_3.2e-3`) levaram de 236 a 241 s, com medianas de 228 a 231 mil
tokens/s. Esta, da 2ª ida, rodou numa GPU mais lenta, com o mesmo código (a mesma impressão digital).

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

A decodificação gulosa entra em laços de repetição. Temperatura, top-k e top-p são tarefa da trilha da graduação
(enunciado, p. 2) e ficam fora deste trabalho.

**Benchmark** (seção 8). Os números vêm de `runs/benchmark/benchmark.csv` (1ª passada) e
`runs/benchmark_2/benchmark.csv` (2ª passada), colunas `tokens_s`, `ms_passo`, `mem_alocada_GiB`,
`mem_reservada_GiB` e `primeiro_passo_s`. Em cada célula, 1ª / 2ª passada, menos na memória, que é alocada /
reservada (igual nas duas passadas):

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

**Por que cada otimização ganhou (ou não).** Previsão de `hipoteses/etapa1.md` (H1 a H4) contra o medido. Tempos de
GPU por passo da 1ª passada (`runs/benchmark/perfil_C<n>.txt`, linhas 3 a 9) e memória alocada do `benchmark.csv`.
- **AMP fp16** (previsto: 1,5–2,3× e memória a 75–90% da do C0; medido: 1,70/1,76× e 83%, de 5,74 para 4,76 GiB): as
  matmuls passam aos tensor cores em fp16, e o GEMM cai de 181,4 para 31,6 ms por passo; a cross-entropy, de 29,4 para
  10,6 ms. As conversões de dtype (`aten::copy_`) vão de 7,9 para 39,0 ms por passo, e o resto do elementwise cai
  ~12 ms: o saldo é +18,7 ms (de 120,6 para 139,3). A GELU e a LayerNorm do livro continuam em fp32, e o ganho do
  passo fica longe dos 5,7× do GEMM.
- **SDPA** (previsto: 1,04–1,15× e −0,35 a −0,50 GiB; medido: 1,16/1,15× e −0,44 GiB): o kernel fundido não
  materializa a matriz de scores de 64 × 4 × 256 × 256 por camada nem passa sobre ela na escala, na máscara e no
  dropout. O elementwise cai 22,7 ms e o GEMM, 5,3 ms; os kernels de atenção custam 2,0 ms a mais que a softmax do
  livro (de 4,6 para 6,6 ms). A memória cai porque o backward recomputa os blocos em vez de guardar a matriz.
- **AdamW fused** (previsto: 1,00–1,05× e memória igual; medido: 1,02/1,03×, abaixo da deriva, e memória igual): o
  otimizador cai de 4,80 para 2,37 ms, mas era só 2,9% do passo de ~165 ms, e somem os 1.150 `.item()` dos 10 passos
  (1.140 do contador de passos do foreach e 10 do `found_inf` lido pelo `scaler.step`). O tempo de GPU do passo cai
  3,0 ms (1,8%), da ordem do ganho medido: nesta escala o otimizador pesa pouco.
- **`torch.compile`** (previsto: 1,7–3,7× e −1,5 a −3,2 GiB; medido: 2,31/2,10× e −2,85 GiB, de 4,32 para 1,47): com
  d = 256, as GEMMs são pequenas, e 72% do tempo de GPU do C3 está em operações elementwise limitadas pela banda de
  memória. O Inductor funde essas cadeias (LayerNorm e GELU do livro, dropouts, conversões e a cross-entropy) em
  kernels Triton: o elementwise cai de 116,3 para 14,4 ms, e os kernels lançados por passo, de 693 para 282. GEMM e
  atenção ficam nos mesmos kernels. A memória cai porque o backward recomputa os intermediários baratos em vez de
  guardá-los e a cross-entropy compilada não guarda os log-probs.

**Comparação com o treino de referência do professor.** O 4,90 de val_loss do treino de referência do notebook do
professor não é comparável com o 4,1155 daqui. Aquele número vem dos 5 primeiros lotes da validação (5,2% dela),
com LR constante de 4e-4; o daqui vem da validação inteira, com warmup e cosseno.

**Viés de seleção.** O `peak_lr` foi escolhido pela val_loss, então o BPB de validação do Treino 1 é um pouco
otimista. O BPB de teste, quando o conjunto de teste for liberado, mede sem esse viés. O LR foi ajustado só no
vanilla e vale para os 4 treinos.

**Treino 4.** É o RoPE, uma das opções do enunciado (p. 3), sem precisar de aprovação; seção 11.

## 10. Etapa 2: Mixture of Experts (treinos 2 e 3)

**Pergunta da trilha** (enunciado, p. 3): o que um MoE ganha sobre o modelo denso, na mesma escala e com o mesmo
orçamento? O FFN de cada bloco vira uma camada MoE com E = 8 especialistas, roteamento top-2 e a loss auxiliar de
balanceamento estilo Switch Transformer (seção 4, "Desvios da Etapa 2"). Os MoE usam o pipeline, o cronograma
(`peak_lr = 6.4e-3`), a seed, os lotes e a plataforma do Treino 1: as configs `moe_ativos.toml`, `moe_totais.toml` e
`moe_totais_sem_aux.toml` são a `vanilla.toml` mais a tabela `[modelo.moe]`, e as de reserva mudam também o
`peak_lr` (um teste confere).

| Execução | Config | Dimensão oculta de cada especialista | Parâmetros totais | Ativos por token | FFN totais / ativos | FLOPs/token teóricos / executados |
|---|---|---|---|---|---|---|
| Treino 1 (vanilla) | `vanilla.toml` | 1.024 (FFN denso) | 11.414.016 | 11.414.016 | 2.102.272 / 2.102.272 | 15.532.032 / 15.532.032 |
| Treino 2: mesmos ativos | `moe_ativos.toml` | 512 | 17.733.120 | 11.423.232 | 8.421.376 / 2.111.488 | 15.548.416 / 28.131.328 |
| Treino 3: mesmos totais | `moe_totais.toml` | 128 | 11.429.376 | 9.847.296 | 2.117.632 / 535.552 | 12.402.688 / 15.548.416 |
| Ablação: treino 3 sem a loss auxiliar | `moe_totais_sem_aux.toml` | 128 | 11.429.376 | 9.847.296 | 2.117.632 / 535.552 | 12.402.688 / 15.548.416 |

Os números são do `contar_parametros` (`gptbr/modelo.py`), conferidos por `tests/test_moe.py`. Ativos por token =
totais − (E − k) especialistas por camada. FLOPs de forward por token, na convenção de `contar_parametros`
(`gptbr/modelo.py`): 2 × (pesos das matmuls, sem `tok_emb` e `pos_emb`, com a cabeça) + 4 × n_layers × n_ctx × d; os teóricos
contam só os k especialistas escolhidos, e os executados, os E do despacho denso. Sobre o vanilla, os ativos do
treino 2 têm +2.304 por camada (o roteador, 2.048, e o bias de saída do 2º especialista, 256), e os totais do treino 3,
+3.840 por camada (o roteador, 2.048, e 7 biases de saída a mais, 1.792). Nos FLOPs os biases não contam: o excesso é
só o do roteador, +16.384 por token (2 × 2.048 × 4 camadas), nos FLOPs teóricos do treino 2 e nos executados do
treino 3.

**Decisões do usuário (2026-12-14)**, gravadas antes da rodada em `hipoteses/etapa2.md`: despacho denso; f pela 1ª
escolha; sem z-loss; com a ablação sem a loss auxiliar; o vanilla rodado de novo na mesma sessão
(`runs/vanilla_etapa2/`), para tokens/s, memória e tempo e como conferência da val_loss (a menos de 0,01 da
oficial); se o treino 2 ou o 3 divergir, LR de reserva de 3.2e-3
e depois 1.6e-3 (configs `_lr3.2e-3` e `_lr1.6e-3`), como desvio declarado, com o vanilla do mesmo LR
(`runs/peak_<valor>/`) como controle; os critérios de colapso, de empate e de especialização; a análise por área com
os 11 centros, o agrupamento dos centros homogêneos e macroáreas por curso (`configs/macroareas_curso.csv`); e os
`roteamento_val.npz` versionados.

**Análise** (`analisar_moe.py`): a utilização dos especialistas ao longo do treino (do `moe.csv`) com o veredito
de colapso; a especialização por tipo de token (citação "(AUTOR, ano)", número, pontuação, palavra funcional e
outros, pelos offsets do tokenizador), com o lift de cada categoria e os tokens de maior lift por especialista; e a
especialização por área, com P(e|c)/P(e), a informação mútua normalizada e o controle pela identidade do token,
P_esperado(e|c) = Σ_tok P(tok|c) · P(e|tok), que separa o efeito de área do efeito de vocabulário.

**Resultados** (rodada de 2026-12-14; os vereditos, as curvas ponto a ponto, as amostras e a análise dos especialistas
estão em `artigo/resultados.md`). Tabela do `comparar.py` (seção 2), com o treino 4 (seção 11), que rodou numa 2ª
execução do notebook, com o código do treino 4 (`runs/rope/ambiente.jsonl`): os logs não dizem se foi a mesma GPU, e os
tokens/s e o tempo dele ficam fora da comparação de custo.

| execução | val_loss final | val_ppl final | val_bpb final | menor val_loss | tokens/s (mediana) | pico do treino (GiB) | pico da execução (GiB) | tempo_s | parâmetros totais | ativos por token | FFN totais | FFN ativos | FLOPs/token teóricos | FLOPs/token executados |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vanilla | 4,1155 | 61,28 | 1,1871 | 4,1155 | 213.840 | 1,466 | 2,174 | 273 | 11.414.016 | 11.414.016 | — | — | — | — |
| vanilla_etapa2 | 4,1039 | 60,58 | 1,1837 | 4,1039 | 174.248 | 1,466 | 2,174 | 329 | 11.414.016 | 11.414.016 | 2.102.272 | 2.102.272 | 15.532.032 | 15.532.032 |
| moe_ativos | 4,1034 | 60,54 | 1,1836 | 4,1034 | 95.941 | 3,689 | 3,689 | 642 | 17.733.120 | 11.423.232 | 8.421.376 | 2.111.488 | 15.548.416 | 28.131.328 |
| moe_totais | 4,1013 | 60,42 | 1,1830 | 4,1013 | 151.583 | 2,130 | 2,174 | 385 | 11.429.376 | 9.847.296 | 2.117.632 | 535.552 | 12.402.688 | 15.548.416 |
| moe_totais_sem_aux | 4,1185 | 61,47 | 1,1879 | 4,1185 | 151.607 | 2,130 | 2,174 | 379 | 11.429.376 | 9.847.296 | 2.117.632 | 535.552 | 12.402.688 | 15.548.416 |
| rope | 3,8707 | 47,97 | 1,1164 | 3,8707 | 173.695 | 1,473 | 2,180 | 319 | 11.348.480 | 11.348.480 | 2.102.272 | 2.102.272 | 15.532.032 | 15.532.032 |

![Curvas dos treinos: loss de treino e de validação, LR e norma do gradiente](runs/comparacao/curvas.png)

As hipóteses têm a numeração de `hipoteses/etapa2.md`. No artigo, a H1 junta as H1 e H2 daqui, as H3 a H5 viram H2 a
H4, e a H5 é a do RoPE (`hipoteses/treino4.md`).

- Nenhum treino divergiu, e o LR de reserva não rodou.
- H1 confirmada pelo intervalo: o treino 2 termina em 4,1034, 0,0121 abaixo do vanilla. A curva não sustenta a
  vantagem, e contra o vanilla da mesma sessão é empate (−0,0006).
- H2 refutada: o treino 3 termina em 4,1013, fora do intervalo previsto (4,135 a 4,195) e não acima do vanilla: 0,0143
  abaixo do oficial, do tamanho da diferença entre os dois vanilla (0,0116), e empate com o da mesma sessão (−0,0027).
- H3 confirmada em tokens/s e tempo (treino 2 com 0,551× os tokens/s do vanilla da mesma sessão) e refutada na
  memória, que ficou acima do previsto.
- H4 confirmada: com a loss auxiliar, a entropia da carga do val fica acima de 0,96 em todos os pontos de validação
  (nos intervalos de treino, cai a 0,81 no passo 70, ainda no warmup); sem ela, há colapso pelo critério nas 4 camadas
  (na camada 0, só pela regra de algum especialista abaixo de 1% dos tokens).
- H5 confirmada por tipo de token e refutada por área: depois do controle pelo vocabulário, ainda há pares acima do
  critério.
- O vanilla rodado de novo na sessão dos MoE terminou 0,0116 abaixo do oficial, e a conferência pré-registrada pedia
  menos de 0,01. Essa é a diferença entre duas execuções da mesma config na T4, do tamanho das diferenças das H1 e H2.

## 11. Treino 4: RoPE

O `pos_emb` aprendido dá lugar ao RoPE (`configs/rope.toml`; código na seção 5), com o pipeline, o cronograma, a seed e
os lotes do Treino 1. O treino usa contexto 256. A avaliação usa 256, 512 e 1024 tokens (`runs/rope/evaluate_val_ctx<N>.txt`),
sempre nos mesmos 1.575.936 tokens do val:

| Contexto | val_loss | perplexidade | BPB | Subida sobre 256 |
|---|---|---|---|---|
| 256 | 3,8707 | 47,97 | 1,1164 | — |
| 512 | 4,2298 | 68,71 | 1,2200 | +0,3592 |
| 1024 | 4,6420 | 103,75 | 1,3389 | +0,7714 |

- Em 256, o RoPE termina 0,2449 abaixo do vanilla (4,1155) e fica abaixo dele nos 10 pontos de validação. Tem o menor
  BPB de validação de todos os treinos, e o `final.pt` dele está versionado.
- H-RoPE (`hipoteses/treino4.md`), parte (a): o RoPE é melhor, como previsto, mas fora do intervalo de 4,015 a 4,105. O
  ganho é 2,4 vezes o maior previsto.
- Parte (b), confirmada: a loss sobe +0,3592 em 512 e +0,7714 em 1024, dentro dos intervalos (+0,03 a +0,6 e +0,25 a
  +1,5). Já em 512, o RoPE fica pior que o vanilla em 256.
- Detalhes em `artigo/resultados.md`.
