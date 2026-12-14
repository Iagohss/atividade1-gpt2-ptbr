# Atividade 1 — GPT-2 do zero em português (trilha de pós-graduação)

GPT-2 do livro *Build a Large Language Model (From Scratch)* (Raschka), treinado do zero no corpus de introduções de
trabalhos acadêmicos da UFCG e comparado com dois Mixture of Experts e com o RoPE, sob o mesmo orçamento de tokens. O
artigo (modelo SBC) é o [`artigo/artigo.pdf`](artigo/artigo.pdf).

## Conteúdo

```
train.py                    treino: loop do Apêndice D, AMP fp16, SDPA, AdamW fused, torch.compile, checkpoint e retomada
evaluate.py                 loss, perplexidade e BPB de um checkpoint num arquivo .txt
benchmark.py                tokens/s e memória de pico antes e depois de cada otimização
analisar_moe.py             utilização e especialização dos especialistas
comparar.py                 curvas e tabela de várias execuções
diagnostico_conferencia.py  gradientes compilado × eager × fp32 nos MoE (Limitações do artigo)
gptbr/                      modelo (livro, SDPA, MoE e RoPE), dados, métricas e checkpoint
configs/                    uma config por experimento
runs/                       logs versionados de cada execução e três final.pt
hipoteses/                  hipóteses gravadas antes dos treinos
tests/                      testes (pytest) e teste de retomada
notebooks/                  notebook do Colab, que roda os comandos abaixo numa T4
artigo/                     artigo (PDF, .docx e .tex), figuras e resultados.md
```

O código copiado de rasbt/LLMs-from-scratch (Apache-2.0, `LICENSE-LLMs-from-scratch.txt`) e do notebook do professor
traz a origem no cabeçalho do arquivo (`gptbr/modelo.py`, `gptbr/dados.py`, `train.py`). Os desvios em relação ao livro
e aos artigos estão no Método do artigo.

## Ambiente

Python 3.11 ou mais novo; para treinar, torch 2.9 ou mais novo.

```bash
python3 -m venv ../.venv-atividade1 && source ../.venv-atividade1/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

O corpus fica fora do repositório, em `../corpus/corpus_ufcg_introducoes_alunos/` (`train.txt`, `val.txt` e
`tokenizer_16k/`). Os treinos rodaram numa Tesla T4 do Colab, pelo notebook `notebooks/atividade1_colab.ipynb`: ele
baixa o corpus, clona este repositório e roda os comandos abaixo, com a saída no Drive.

## Protocolo

Todos os treinos usam a semente 123, os mesmos lotes e uma época: 1.675 passos de 64 × 256 tokens (27.443.200
tokens), contexto 256, warmup de 5%, decaimento por cosseno e `peak_lr = 6.4e-3`. O `peak_lr` saiu de uma varredura
feita só no vanilla, o que favorece o vanilla. As quatro otimizações do treino 1 ficam ligadas em todos os treinos. A
loss de validação é medida no val inteiro a cada 10% do treino. A cada 500 passos, o checkpoint de retomada grava
modelo, otimizador, GradScaler, RNG e passo; o LR e a posição dos lotes saem do passo. As hipóteses foram gravadas
antes dos treinos: `hipoteses/etapa1.md` (com o adendo), `etapa2.md` e `treino4.md`, e as duas últimas foram
commitadas antes dos treinos correspondentes.

## Um comando por experimento

Os comandos rodam da raiz do repositório. `<corpus>` é a pasta do corpus; `<saída>` é a pasta do Drive
(`/content/drive/MyDrive/Atividade1_checkpoints` no Colab).

| Experimento | Comando |
|---|---|
| Testes | `python -m pytest` |
| Retomada exata em CPU | `python tests/retomada.py --config configs/teste_cpu.toml --corpus <corpus> --cache-dir cache > runs/retomada_cpu/vanilla.txt 2>&1` |
| Retomada exata em CPU, com MoE | `python tests/retomada.py --config configs/teste_cpu_moe.toml --corpus <corpus> --cache-dir cache > runs/retomada_cpu/moe.txt 2>&1` |
| Retomada na GPU | `mkdir -p <saída>/runs/retomada_gpu && python -u tests/retomada.py --config configs/teste_gpu.toml --corpus <corpus> --cache-dir /tmp/cache_retomada --dispositivo cuda 2>&1 \| tee <saída>/runs/retomada_gpu/saida.txt` |
| Treino 1: benchmark das otimizações (a 2ª passada usa `--out <saída>/runs/benchmark_2`) | `python benchmark.py --config configs/vanilla.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/benchmark --perfil` |
| Treino 1: varredura do `peak_lr` (`4e-4`, `8e-4`, `1.6e-3`, `3.2e-3`, `6.4e-3` e `1.28e-2`) | `python train.py --config configs/varredura_lr/peak_<valor>.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/peak_<valor> --resume` |
| Treino 1: vanilla (o `runs/vanilla/` versionado é a cópia de `runs/peak_6.4e-3/`, de config idêntica) | `python train.py --config configs/vanilla.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/vanilla --resume` |
| Treino 2: MoE com os mesmos parâmetros ativos | `python train.py --config configs/moe_ativos.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/moe_ativos --resume` |
| Treino 3: MoE com os mesmos parâmetros totais | `python train.py --config configs/moe_totais.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/moe_totais --resume` |
| Ablação: treino 3 sem a loss de balanceamento | `python train.py --config configs/moe_totais_sem_aux.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/moe_totais_sem_aux --resume` |
| Vanilla de novo, na sessão dos MoE (custo na mesma GPU e variação entre execuções) | `python train.py --config configs/vanilla.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/vanilla_etapa2 --resume` |
| Treino 4: RoPE no lugar do embedding posicional aprendido | `python train.py --config configs/rope.toml --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/rope --resume` |
| BPB de um checkpoint | `python evaluate.py --ckpt runs/vanilla/final.pt --arquivo <corpus>/val.txt --tokenizer <corpus>/tokenizer_16k/tokenizer.json` |
| Extrapolação do RoPE, com `<N>` = 256, 512 e 1024 | `python evaluate.py --ckpt <saída>/runs/rope/final.pt --arquivo <corpus>/val.txt --tokenizer <corpus>/tokenizer_16k/tokenizer.json --contexto <N> > <saída>/runs/rope/evaluate_val_ctx<N>.txt` |
| Roteamento de um MoE no val | `python analisar_moe.py dump --ckpt <saída>/runs/<nome>/final.pt --data-dir <corpus> --cache-dir <saída>/cache --out <saída>/runs/<nome>` |
| Utilização e especialização dos especialistas | `python analisar_moe.py analisar --run runs/<nome> --data-dir <corpus> --cache-dir cache` |
| Curvas e tabela da varredura | `python comparar.py runs/peak_4e-4 runs/peak_8e-4 runs/peak_1.6e-3 runs/peak_3.2e-3 runs/peak_6.4e-3 runs/peak_1.28e-2 --saida runs/varredura_lr/curvas` |
| Curvas e tabela dos treinos | `python comparar.py runs/vanilla runs/vanilla_etapa2 runs/moe_ativos runs/moe_totais runs/moe_totais_sem_aux runs/rope --saida runs/comparacao/curvas` |
| Figuras do artigo | `python artigo/figuras.py` |
| Diagnóstico compile × eager dos MoE (Limitações do artigo) | `python diagnostico_conferencia.py cuda <saída>/runs/conferencia_etapa2_diagnostico.txt <corpus> <saída>/cache vanilla moe_ativos moe_totais` |

Com `--resume`, o mesmo comando inicia o treino ou o retoma do último checkpoint. O `train.py` grava em
`<saída>/runs/<nome>/`:
- `log.csv`: loss de treino e de validação, perplexidade, BPB, LR, norma do gradiente, tokens/s, memória de pico e tempo;
- `moe.csv` (só nos MoE): carga e entropia de cada especialista ao longo do treino;
- `ambiente.jsonl`: versões, GPU e impressão digital do código;
- `parametros.json`: parâmetros totais e ativos por token e FLOPs por token;
- `ckpt/` (checkpoints de retomada), `final.pt`, `final.sha256` e `amostras.txt` (os 3 prompts fixos).

O `evaluate.py` imprime loss, perplexidade, BPB e o SHA-256 do checkpoint, e recusa um `tokenizer.json` diferente do
usado no treino. As configs `moe_*_lr*.toml` são o LR de reserva pré-registrado e não rodaram, porque nenhum treino
divergiu.

## Checkpoints finais

| Experimento | Arquivo | SHA-256 | BPB de validação | BPB de teste |
|---|---|---|---|---|
| Treino 1: vanilla otimizado | `runs/vanilla/final.pt` | `e0161334c4cfee5f1559cae2bbbd8a0cbe67faa239a49ef18b66eaf8d3a92d27` | 1,1871 | a liberar |
| Treino 2: MoE, mesmos parâmetros ativos | `runs/moe_ativos/final.pt` | `ffe69de94f1d6134ac744989a9aabf23bd860e648fe7eb34d8aa194bfa1e75a6` | 1,1836 | a liberar |
| Treino 3: MoE, mesmos parâmetros totais | `runs/moe_totais/final.pt` | `466626611307763e4aae403b2420ad7408d9e68fe13654fcfb0b5ff102191221` | 1,1830 | a liberar |
| Ablação: treino 3 sem a loss de balanceamento | `runs/moe_totais_sem_aux/final.pt` | `86cb23b3d0584e44d363920464cdbb941a04732e0fc95d3792ea543b22d53eef` | 1,1879 | — |
| Vanilla da sessão dos MoE | `runs/vanilla_etapa2/final.pt` | `a29df01f3e8f8c5316828abc483b4eda999539ff8b190b847c9c3bcdbe73937b` | 1,1837 | — |
| Treino 4: RoPE (melhor modelo) | `runs/rope/final.pt` | `7b709f8db181dea6f46779c8bf56890ad6c15d9f49782cd9592ab6de105be67e` | 1,1164 | a liberar |

Para conferir: `cd runs/<nome> && sha256sum -c final.sha256`. O repositório guarda o `final.pt` do vanilla, do treino 3
e do RoPE, o melhor modelo (menor BPB de validação). Os outros ficam no Drive, em
`MyDrive/Atividade1_checkpoints/runs/<nome>/final.pt`. O BPB de validação é a linha `bpb` de
`runs/<nome>/evaluate_val.txt`. O de teste entra em até 48 h depois da liberação do conjunto de teste:
`python evaluate.py --ckpt runs/<nome>/final.pt --arquivo <teste.txt> --tokenizer <corpus>/tokenizer_16k/tokenizer.json > runs/<nome>/evaluate_test.txt`.

## Resultados

Valores finais da validação e do custo, de `runs/<nome>/log.csv` (última linha) e `runs/<nome>/parametros.json`. A
análise e os vereditos das hipóteses estão no artigo; a origem de cada número, em `artigo/resultados.md`.

| Execução | val_loss | PPL | BPB | Parâmetros totais / ativos | tokens/s | Memória de pico, treino / execução (GiB) | Tempo (s) |
|---|---|---|---|---|---|---|---|
| Treino 1: vanilla | 4,1155 | 61,28 | 1,1871 | 11.414.016 / 11.414.016 | 213.840 | 1,47 / 2,17 | 273 |
| Vanilla da sessão dos MoE | 4,1039 | 60,58 | 1,1837 | 11.414.016 / 11.414.016 | 174.248 | 1,47 / 2,17 | 329 |
| Treino 2: MoE, mesmos ativos | 4,1034 | 60,54 | 1,1836 | 17.733.120 / 11.423.232 | 95.941 | 3,69 / 3,69 | 642 |
| Treino 3: MoE, mesmos totais | 4,1013 | 60,42 | 1,1830 | 11.429.376 / 9.847.296 | 151.583 | 2,13 / 2,17 | 385 |
| Ablação: sem a loss de balanceamento | 4,1185 | 61,47 | 1,1879 | 11.429.376 / 9.847.296 | 151.607 | 2,13 / 2,17 | 379 |
| Treino 4: RoPE | 3,8707 | 47,97 | 1,1164 | 11.348.480 / 11.348.480 | 173.695 | 1,47 / 2,18 | 319 |

- O custo dos MoE (tokens/s, memória e tempo) se compara com o vanilla da sessão dos MoE. O RoPE rodou numa 2ª execução
  do notebook e fica fora da comparação de custo.
- Os ativos do treino 2 e os totais do treino 3 passam os do vanilla em 9.216 e 15.360 (o roteador e os biases dos
  especialistas). O RoPE não tem o `pos_emb` (−65.536).
- Extrapolação do RoPE (`runs/rope/evaluate_val_ctx<N>.txt`): loss de 3,8707 em 256 tokens, 4,2298 em 512 (+0,3592) e
  4,6420 em 1024 (+0,7714).
- Amostras dos 3 prompts fixos: `runs/<nome>/amostras.txt`. Utilização dos especialistas: `runs/<moe>/moe.csv` e
  `runs/<moe>/analise/` (`analise.md` e `utilizacao.png`).

![Curvas dos treinos: loss de treino e de validação, LR e norma do gradiente](runs/comparacao/curvas.png)

## Treino 1: tokens/s e memória antes e depois das otimizações

Rodadas curtas de 200 passos medidos, com cada otimização somada à anterior (`runs/benchmark/benchmark.csv` e
`runs/benchmark_2/benchmark.csv`):

| Config | O que muda | tokens/s (1ª / 2ª passada) | × anterior | Memória alocada (GiB) |
|---|---|---|---|---|
| C0 | fp32, atenção do livro, AdamW foreach, sem compile | 49.910 / 47.595 | — | 5,74 |
| C1 | + AMP fp16 com GradScaler | 84.873 / 83.649 | 1,70 / 1,76 | 4,76 |
| C2 | + SDPA | 98.522 / 96.003 | 1,16 / 1,15 | 4,32 |
| C3 | + AdamW fused | 100.683 / 98.548 | 1,02 / 1,03 | 4,32 |
| C4 | + `torch.compile` | 232.391 / 207.182 | 2,31 / 2,10 | 1,47 |
| C0 de novo, no fim | mede a deriva da GPU | 46.880 / 44.861 | 0,94 / 0,94 do C0 | 5,74 |

Por que cada otimização ganhou ou não. Os tempos de GPU por passo estão em `runs/benchmark/perfil_C<n>.txt`, e as
previsões, em `hipoteses/etapa1.md`.
- **AMP**: as matmuls vão para os tensor cores em fp16, e o GEMM cai de 181,4 para 31,6 ms por passo. A LayerNorm e a
  GELU do livro continuam em fp32, e as conversões de dtype custam tempo: o passo ganha bem menos que o GEMM.
- **SDPA**: na T4 roda o kernel memory-efficient, porque o Flash exige arquitetura sm80 ou mais nova. O kernel não
  materializa a matriz de scores de 64 × 4 × 256 × 256 por camada: −22,7 ms de elementwise e −0,44 GiB.
- **AdamW fused**: o otimizador cai de 4,80 para 2,37 ms, mas é só ~3% do passo. O ganho fica abaixo da deriva de ~6%
  entre os dois C0 e é inconclusivo.
- **`torch.compile`**: com dimensão 256, 72% do tempo de GPU do C3 vai para operações elementwise, limitadas pela banda
  de memória. O Inductor as funde em kernels Triton (de 116,3 para 14,4 ms) e recomputa no backward o que antes
  guardava (memória de 4,32 para 1,47 GiB). O clock da GPU caiu no C4, então esse ganho está subestimado.
