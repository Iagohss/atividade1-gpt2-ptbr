# Resultados dos treinos (base do artigo)

Todos os números saem dos logs versionados em `runs/`: os da Etapa 2 e do treino 4 vieram no `saidas.zip` das duas
rodadas de 2026-12-14 no Colab, e os da Etapa 1, no `etapa1_saidas.zip`. Cada treino rodou numa sessão só, sem retomada (`passo_inicial` 0 no `ambiente.jsonl`), numa Tesla T4 com
Python 3.13.18, torch 2.14.1+cu130, CUDA 13.0 e Triton 3.8.0. Na 1ª rodada, os quatro treinos da Etapa 2 têm a mesma
impressão digital do código: `1c7cb7a881c688c41e31703cb6e786e90cc1714a5097a0cb966ea67c62df2cb7`. O treino 4 (RoPE)
rodou na 2ª, com o código do commit `d94d67b`, de impressão digital
`9c2aa4457d04f42ec089631e9b4790f0fbcdc76c998d35ea908cb7cf2694c7e4`. O Treino 1 oficial (`runs/vanilla/`) é da Etapa 1
e rodou em outra sessão, com a impressão digital `9f90b4e1…7e9f`.

Os nomes das hipóteses são os do pré-registro: H1 a H5 de `hipoteses/etapa2.md` e H-RoPE de `hipoteses/treino4.md`.

## 1. Tabela dos treinos

| Execução | val_loss | ppl | BPB | Parâmetros totais | Ativos por token | tokens/s (mediana) | Pico do treino (GiB) | Pico da execução (GiB) | Tempo (s) |
|---|---|---|---|---|---|---|---|---|---|
| Treino 1: vanilla (`runs/vanilla/`) | 4,1155 | 61,28 | 1,1871 | 11.414.016 | 11.414.016 | 213.840 | 1,466 | 2,174 | 273 |
| Vanilla da mesma sessão dos MoE (`runs/vanilla_etapa2/`) | 4,1039 | 60,58 | 1,1837 | 11.414.016 | 11.414.016 | 174.248 | 1,466 | 2,174 | 329 |
| Treino 2: MoE, mesmos ativos (`runs/moe_ativos/`) | 4,1034 | 60,54 | 1,1836 | 17.733.120 | 11.423.232 | 95.941 | 3,689 | 3,689 | 642 |
| Treino 3: MoE, mesmos totais (`runs/moe_totais/`) | 4,1013 | 60,42 | 1,1830 | 11.429.376 | 9.847.296 | 151.583 | 2,130 | 2,174 | 385 |
| Ablação: treino 3 sem a loss auxiliar (`runs/moe_totais_sem_aux/`) | 4,1185 | 61,47 | 1,1879 | 11.429.376 | 9.847.296 | 151.607 | 2,130 | 2,174 | 379 |
| Treino 4: RoPE (`runs/rope/`) | 3,8707 | 47,97 | 1,1164 | 11.348.480 | 11.348.480 | 173.695 | 1,473 | 2,180 | 319 |

- A tabela é a saída do `comparar.py` (README, seção 2), que lê o `log.csv` e o `parametros.json` de cada pasta.
- val_loss, ppl e BPB vêm da última linha do `log.csv` (passo 1.675, 27.443.200 tokens). São iguais às linhas `loss`,
  `perplexidade` e `bpb` do `evaluate_val.txt` de cada pasta, que avalia os mesmos 1.575.936 tokens e 7.882.503 bytes do
  val.
- tokens/s é a mediana da coluna `tokens_s`. O pico do treino é o `mem_pico_GiB` do passo 160, a última linha antes da
  1ª validação, que roda em fp32. O pico da execução é o máximo da coluna. O tempo é o `tempo_s` da última linha: a
  sessão inteira, com a compilação e as 10 validações.
- FLOPs de forward por token executados (`parametros.json`): 15.532.032 no vanilla, 28.131.328 no treino 2 (1,81×) e
  15.548.416 no treino 3 e na ablação. Os teóricos, só com os 2 especialistas escolhidos: 15.548.416 no treino 2 e
  12.402.688 no treino 3.
- O mesmo vanilla rodou a 213.840 tokens/s na sessão da Etapa 1 e a 174.248 na sessão dos MoE (0,815×). Por isso a H3
  compara o custo contra o `vanilla_etapa2`. A loss e o BPB do Treino 1 continuam sendo os de `runs/vanilla/`. O RoPE
  rodou na 2ª rodada (outra execução do notebook; os logs não dizem se foi a mesma GPU), e por isso os tokens/s e o
  tempo dele não entram nessa comparação.
- Menor BPB de validação: o treino 4, RoPE (1,1164). Entre os MoE, o menor é o do treino 3 (1,1830). Os `final.pt` dos
  dois estão versionados, em `runs/rope/` e `runs/moe_totais/`.

## 2. Divergência

Pela definição pré-registrada (`hipoteses/etapa2.md`), um treino diverge se o `train.py` para por loss não finita, se
alguma val_loss é NaN ou inf, ou se a val_loss final fica acima da menor val_loss da execução (colunas "val_loss final"
e "menor val_loss" do `comparar.py`).

| Execução | Loss não finita | val_loss final | Menor val_loss | Divergiu |
|---|---|---|---|---|
| `vanilla` | não | 4,1155 | 4,1155 | não |
| `vanilla_etapa2` | não | 4,1039 | 4,1039 | não |
| `moe_ativos` | não | 4,1034 | 4,1034 | não |
| `moe_totais` | não | 4,1013 | 4,1013 | não |
| `moe_totais_sem_aux` | não | 4,1185 | 4,1185 | não |
| `rope` | não | 3,8707 | 3,8707 | não |

Nenhum treino divergiu. As 175 linhas de cada `log.csv` têm train_loss finita, e a val_loss cai a cada um dos 10 pontos
de validação nas seis execuções. O LR de reserva não rodou.

## 3. Val_loss nos 10 pontos de validação

Coluna `val_loss` do `log.csv`, nas linhas dos pontos `k · 1.675 // 10`. Os lotes e os tokens de cada ponto são os
mesmos em todas as execuções.

| ponto | passo | tokens (milhões) | `vanilla` | `vanilla_etapa2` | `moe_ativos` | `moe_totais` | `moe_totais_sem_aux` | `rope` |
|---|---|---|---|---|---|---|---|---|
| 1 | 167 | 2,74 | 5,8429 | 5,8387 | 5,8103 | 5,8189 | 5,8665 | 5,3374 |
| 2 | 335 | 5,49 | 5,2792 | 5,2628 | 5,2852 | 5,2370 | 5,2603 | 4,7287 |
| 3 | 502 | 8,22 | 4,9222 | 4,8933 | 4,9659 | 4,9182 | 4,9091 | 4,4659 |
| 4 | 670 | 10,98 | 4,6660 | 4,6465 | 4,6901 | 4,6341 | 4,6338 | 4,2967 |
| 5 | 837 | 13,71 | 4,4869 | 4,4736 | 4,5051 | 4,4479 | 4,4621 | 4,1714 |
| 6 | 1.005 | 16,47 | 4,3472 | 4,3361 | 4,3558 | 4,3137 | 4,3304 | 4,0691 |
| 7 | 1.172 | 19,20 | 4,2439 | 4,2297 | 4,2397 | 4,2136 | 4,2314 | 3,9796 |
| 8 | 1.340 | 21,95 | 4,1669 | 4,1553 | 4,1563 | 4,1444 | 4,1624 | 3,9157 |
| 9 | 1.507 | 24,69 | 4,1254 | 4,1143 | 4,1139 | 4,1093 | 4,1268 | 3,8793 |
| 10 | 1.675 | 27,44 | 4,1155 | 4,1039 | 4,1034 | 4,1013 | 4,1185 | 3,8707 |

Diferenças ponto a ponto (positivo: a primeira execução está pior):

| diferença | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| `moe_ativos` − `vanilla` | -0,0326 | +0,0059 | +0,0437 | +0,0241 | +0,0182 | +0,0085 | -0,0042 | -0,0106 | -0,0115 | -0,0121 |
| `moe_totais` − `vanilla` | -0,0239 | -0,0422 | -0,0040 | -0,0319 | -0,0390 | -0,0336 | -0,0303 | -0,0225 | -0,0161 | -0,0143 |
| `vanilla_etapa2` − `vanilla` | -0,0041 | -0,0164 | -0,0288 | -0,0195 | -0,0133 | -0,0112 | -0,0142 | -0,0115 | -0,0112 | -0,0116 |
| `moe_ativos` − `vanilla_etapa2` | -0,0284 | +0,0224 | +0,0726 | +0,0436 | +0,0315 | +0,0197 | +0,0100 | +0,0009 | -0,0003 | -0,0006 |
| `moe_totais` − `vanilla_etapa2` | -0,0198 | -0,0258 | +0,0249 | -0,0124 | -0,0257 | -0,0224 | -0,0161 | -0,0110 | -0,0050 | -0,0027 |
| `moe_totais_sem_aux` − `moe_totais` | +0,0476 | +0,0232 | -0,0091 | -0,0003 | +0,0142 | +0,0167 | +0,0178 | +0,0181 | +0,0175 | +0,0172 |
| `rope` − `vanilla` | -0,5055 | -0,5505 | -0,4562 | -0,3693 | -0,3155 | -0,2782 | -0,2643 | -0,2512 | -0,2461 | -0,2449 |
| `rope` − `vanilla_etapa2` | -0,5013 | -0,5341 | -0,4274 | -0,3498 | -0,3022 | -0,2670 | -0,2501 | -0,2397 | -0,2350 | -0,2333 |

Os cinco treinos com o `pos_emb` aprendido terminam numa faixa de 0,0172 de val_loss (de 4,1013 a 4,1185). As duas
execuções do vanilla diferem em 0,0116 no fim e ficam separadas em todos os 10 pontos. O RoPE termina em 3,8707, 0,2306
abaixo do melhor deles (o treino 3), e fica abaixo do vanilla em todos os 10 pontos.

## 4. Vereditos das hipóteses

Critérios pré-registrados: empate quando |Δval_loss| < 0,01; pela nota do pré-registro, com uma seed só, diferenças
entre 0,01 e 0,02 pedem apoio na forma das curvas (Kaplan et al. estimam ~0,02 entre seeds). H1, H2 e H-RoPE têm como
referência o Treino 1 oficial (4,1155). A H3 compara contra o `vanilla_etapa2`.

### H1. Com os mesmos ativos, o MoE é melhor que o vanilla: confirmada pelo intervalo, sem apoio das curvas

- Previsto: val_loss final do treino 2 entre 4,055 e 4,105.
- Medido: 4,1034. Fica dentro do intervalo, a 0,0016 do limite de cima, com Δ = −0,0121 sobre o vanilla oficial.
- Pela nota do pré-registro, a diferença está entre 0,01 e 0,02 e pede apoio nas curvas. As curvas não dão esse apoio:
  o treino 2 fica acima do vanilla nos pontos 2 a 6 (até +0,0437 no passo 502) e só passa abaixo dele do ponto 7 em
  diante.
- Contra o vanilla da mesma sessão, o treino 2 termina 0,0006 abaixo: empate pelo critério.

### H2. Com os mesmos totais, o MoE é pior que o vanilla: refutada

- Previsto: val_loss final do treino 3 entre 4,135 e 4,195, de 0,02 a 0,08 acima do vanilla.
- Medido: 4,1013. O resultado sai do intervalo pelo lado oposto: 0,0143 abaixo do vanilla oficial, e abaixo dele nos
  10 pontos (de −0,0040 a −0,0422).
- Contra o vanilla da mesma sessão: −0,0027 no fim (empate pelo critério), abaixo dele em 9 dos 10 pontos.

### H3. Mesmos ativos não é mesmo custo: confirmada em tokens/s e tempo, refutada na memória

Contra o `vanilla_etapa2` (174.248 tokens/s, picos de 1,466 e 2,174 GiB, 329 s):

| Medida | Treino 2: previsto | Treino 2: medido | Treino 3: previsto | Treino 3: medido |
|---|---|---|---|---|
| tokens/s (razão MoE/vanilla) | 0,48 a 0,62 | 0,551: dentro | 0,80 a 0,95 | 0,870: dentro |
| pico do treino (GiB) | 1,9 a 2,5 | 3,689: acima | 1,47 a 1,70 | 2,130: acima |
| pico da execução (GiB) | 2,25 a 2,55 | 3,689: acima | 2,17 a 2,30 | 2,174: dentro |
| tempo de parede (razão MoE/vanilla) | 1,6 a 2,2 | 1,950: dentro | 1,1 a 1,45 | 1,170: dentro |

- 5 dos 8 intervalos se confirmam. Os 3 que falham são de memória, e os três ficam acima do previsto.
- Com praticamente os mesmos ativos do vanilla (11.423.232 contra 11.414.016), o treino 2 processa 0,551× os tokens/s
  do vanilla e leva 1,950× o tempo.
- No pico do treino, o excesso sobre o vanilla é de +2,223 GiB no treino 2 e de +0,664 GiB no treino 3. A conta
  pré-registrada considerava a pré-ativação dos 8 especialistas (128 MiB em fp16 por camada no treino 2). O log não diz
  quais tensores ocupam o resto.
- A ablação custa o mesmo que o treino 3: 0,870× os tokens/s e 2,130 GiB no pico do treino.

### H4. A loss auxiliar evita o colapso; sem ela, a carga desbalanceia: confirmada

- Com a aux, os treinos 2 e 3 rodaram com o `peak_lr` do vanilla (6,4e-3) sem divergir (seção 2) e sem colapso. A menor
  entropia normalizada da carga do val, nas 4 camadas e nos 10 pontos, é 0,986 no treino 2 e 0,965 no treino 3
  (previsto: ≥ 0,90). No fim, as entropias ficam entre 0,993 e 0,999, e a aux média por camada é 0,9995 no treino 2 e
  0,9984 no treino 3 (1 é a carga balanceada).
- Sem a aux, no fim, a pior camada é a 2, com entropia 0,167. Ela fica 0,831 abaixo da camada 2 do treino 3, que tem
  0,999 (previsto: pelo menos 0,1 abaixo).
- Pelo critério, o colapso aparece nas 4 camadas da ablação: nas camadas 1, 2 e 3 desde o passo 335 (2º ponto de
  validação) e na camada 0 desde o passo 670. O pré-registro dava o colapso como provável (~60%).
- Na camada 2 da ablação, a entropia é 0,000 no 1º ponto (passo 167), com 99,999% dos tokens num especialista só, e
  sobe até 0,167 no fim, quando um especialista ainda recebe 93,4% dos tokens pela 1ª escolha. Na camada 3, dois
  especialistas recebem 47,9% e 49,9%. A aux, medida mas fora da loss, cai de 4,457 no passo 167 para 3,011 no fim.
- A val_loss da ablação é 4,1185, +0,0172 sobre o treino 3 (previsto: de −0,01 a +0,04). Acima do treino 3 em 8 dos 10
  pontos.

### H5. Os especialistas se especializam por tipo de token, e não por área: confirmada no tipo de token, refutada na área

Tipo de token (confirmada):
- O número de pares especialista × categoria com lift ≥ 2 pela 1ª escolha, numa categoria com ≥ 1% dos tokens, é 22 no
  treino 2, 26 no treino 3 e 20 na ablação.
- Os maiores lifts estão nas categorias raras, como previsto. Maior lift pela 1ª escolha, em qualquer camada e
  especialista:

| Categoria (taxa-base no val) | Treino 2 | Treino 3 | Ablação |
|---|---|---|---|
| número (1,52%) | 9,11 | 6,24 | 20,81 |
| citação (2,10%) | 6,00 | 7,61 | 12,94 |
| pontuação (10,67%) | 4,59 | 4,60 | 9,22 |
| palavra funcional (27,89%) | 3,20 | 3,52 | 3,04 |

- Na ablação, os três maiores vêm de especialistas quase vazios, com 0,25%, 0,05% e 0,90% dos tokens pela 1ª escolha
  (seção 6).

- Ressalva: o lift não passa de 1/P(categoria), que vale 65,9 em número, 47,7 em citação, 9,4 em pontuação e 3,6 em
  palavra funcional. Medida pela fração dos tokens, e não pelo lift, a especialização mais forte entre as quatro
  categorias, nos treinos 2 e 3, é a de palavras funcionais. No treino 3, 98,1% dos tokens do especialista 7 da camada 0
  são palavras funcionais (' da', ' de', ' do', ' a'). Na ablação, 98,4% dos tokens do especialista 3 da camada 0
  são pontuação, mas ele recebe só 0,90% dos tokens. No treino 2, o especialista de maior lift em número (camada 2, especialista 6)
  tem 13,8% de números entre os seus tokens.

Área (refutada):
- Como previsto, a razão bruta P(e|c)/P(e) se afasta de 1 por até 0,255 a 0,356 no treino 2 e 0,381 a 0,509 no treino 3,
  conforme o agrupamento (só áreas com ≥ 20 documentos).
- Mas, depois do controle pelo vocabulário, há pares acima do critério (|P(e|c)/P_esperado(e|c) − 1| ≥ 0,1) nos três
  agrupamentos e nos dois MoE:

| Agrupamento | Pares no treino 2 | Maior desvio no treino 2 | Pares no treino 3 | Maior desvio no treino 3 |
|---|---|---|---|---|
| centro | 28 | 0,249 | 41 | 0,451 |
| área do centro | 9 | 0,210 | 14 | 0,336 |
| macroárea do curso | 12 | 0,237 | 19 | 0,402 |

- O controle refeito só com os tokens que aparecem em ≥ 3 centros dá praticamente os mesmos desvios (no máximo 0,250 no
  treino 2 e 0,451 no treino 3).
- Maior desvio de cada MoE, em qualquer agrupamento: 0,249 no treino 2, 0,451 no treino 3 e 8,586 na ablação. O da
  ablação vem de um especialista quase vazio (camada 3, especialista 3).
- Nos dois MoE, o maior desvio é do especialista 2 da camada 2:
  - no treino 3, +0,336 em humanidades e −0,210 em engenharias (área do centro), e −0,451 no CSTR (centro). Esse
    especialista recebe sobretudo palavras funcionais e pontuação (lifts 2,68 e 1,70), e os tokens de maior lift dele são
    'Segundo', ' conforme', ' intitulado' e ':'. Nos textos de humanidades, ele recebe 33,6% mais tokens do que o
    vocabulário prevê;
  - no treino 2, +0,249 no CCT e +0,210 em engenharias (área do centro).
- A área carrega pouca informação sobre o roteamento: a NMI entre área e especialista fica em no máximo 0,0046 no
  treino 2 e 0,0076 no treino 3, em todas as camadas e agrupamentos.

### H-RoPE. O RoPE é melhor em 256 e não extrapola: (a) melhor, mas fora do intervalo; (b) confirmada

Parte (a):
- Previsto: val_loss do RoPE em 256 entre 4,015 e 4,105 (BPB entre 1,158 e 1,184), de 0,01 a 0,10 abaixo do vanilla.
- Medido: 3,8707 (BPB 1,1164), 0,2449 abaixo do vanilla. O RoPE é melhor, como previsto, mas o ganho é 2,4 vezes o maior
  ganho previsto, e o valor fica fora do intervalo, do lado de baixo. O pré-registro lista o que refuta a parte (a):
  empate, RoPE pior que o vanilla ou treino que diverge. Nada disso aconteceu.
- Contra o `vanilla_etapa2`, a diferença é de 0,2333, cerca de 20 vezes a diferença entre as duas execuções do vanilla
  (0,0116).
- O RoPE fica abaixo do vanilla nos 10 pontos de validação. A diferença diminui do ponto 2 (−0,5505) até o fim
  (−0,2449). No ponto 6 (passo 1.005, 60% dos tokens), o RoPE já fica abaixo da val_loss final do vanilla.

Parte (b):
- Previsto: sobre a val_loss do próprio RoPE em 256, uma subida de +0,03 a +0,6 em 512 e de +0,25 a +1,5 em 1024, com
  a loss de 1024 acima da de 512.
- Medido: +0,3592 em 512 (4,2298) e +0,7714 em 1024 (4,6420). A loss de 1024 passa a de 512 em 0,4122. Confirmada.
- Em 512, o RoPE já fica 0,1143 acima do vanilla em 256.
- As duas subidas ficam dentro das faixas do rotary nas tabelas do ALiBi citadas no pré-registro: de +0,05 a +0,48 em
  ~2L e de +0,36 a +0,83 em ~4L.

Os números da parte (b) saem de `runs/rope/evaluate_val_ctx<N>.txt` (seção 7).

### Conferências pré-registradas (não são hipóteses)

- Vanilla da mesma sessão a menos de 0,01 da val_loss oficial: **não confere**. A diferença é de 0,0116 (4,1039 contra
  4,1155), com a mesma config, a mesma seed e os mesmos lotes (a train_loss do passo 10 é 9.470223236083985 nos dois
  `log.csv`), mas com o código da Etapa 2 (impressão digital `1c7cb7a8…`, contra `9f90b4e1…` do oficial), que acrescentou
  o MoE sem mudar as contas do vanilla. O
  `vanilla_etapa2` fica abaixo do oficial nos 10 pontos (de 0,0041 a 0,0288). É a diferença entre duas execuções da mesma
  config na T4, e ela tem o tamanho das diferenças das H1 e H2.
- Contagens das k escolhas no `roteamento_val.npz` iguais à carga do val na última linha do `moe.csv`: confere nos três
  MoE (linha "Conferência" de cada `analise.md`).

## 5. Amostras dos 3 prompts fixos

O `train.py` gera as amostras no fim do treino, com decodificação gulosa de 50 tokens. Em todas as execuções o texto cai
em laços de repetição em pelo menos um prompt ("a partir da década de 1980", "a violência doméstica", "a qualidade da
água", "de controle de sistemas"). O RoPE não entra em laço nos prompts 2 e 3 (no 3, o vanilla oficial também não), mas
no 1 repete "de controle de sistemas" até o fim; três amostras gulosas não bastam para separar os modelos.

`runs/vanilla/amostras.txt`:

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

`runs/vanilla_etapa2/amostras.txt`:

```
--- Nos últimos anos,
Nos últimos anos, o Brasil é um dos maiores produtores mundiais de frutas, sendo que o Brasil é um dos mais importantes produtores mundiais, sendo que o maior produtor de frutas, sendo o maior produtor de frutas, sendo o maior produtor de frutas, sendo o maior produtor de

--- Este trabalho tem como objetivo
Este trabalho tem como objetivo geral analisar a relação entre a vida e a mulher no Brasil, bem como a violência doméstica e a violência doméstica.

1.1.1 Objetivo Geral

Analisar a violência doméstica e a violência doméstica e a violência doméstica, bem como a

--- No contexto brasileiro,
No contexto brasileiro, o que se refere à sua formação, a partir da década de 1980, a partir da década de 1980, a partir da década de 1980, a partir da década de 1980, a partir da década de 1980, a partir da década de 1980,
```

`runs/moe_ativos/amostras.txt`:

```
--- Nos últimos anos,
Nos últimos anos, o que se refere ao fato de que a população de forma mais adequada, a população é um dos principais fatores que afetam a saúde, a saúde e a saúde, a fim de garantir a saúde e a saúde pública.

A partir da década

--- Este trabalho tem como objetivo
Este trabalho tem como objetivo analisar a influência da relação entre a população negra e a mulher negra no município de Cajazeiras-PB.

O primeiro capítulo, intitulado “A cidade de Cajazeiras”, intitulado “A cidade de Cajazeiras, no qual se refere à cidade de Cajazeiras, no

--- No contexto brasileiro,
No contexto brasileiro, a partir da década de 1970, a partir da década de 1980, a partir da década de 1980, a partir da década de 1980, a partir da década de 1980, a partir de 1980, a partir da década de 1980, a partir da
```

`runs/moe_totais/amostras.txt`:

```
--- Nos últimos anos,
Nos últimos anos, o que se refere à sua capacidade de se obter uma maior eficiência no desenvolvimento de um produto, que pode ser utilizado como um produto de produção, o que pode ser utilizado como um produto de produção de produtos, produtos e produtos, além de ser um

--- Este trabalho tem como objetivo
Este trabalho tem como objetivo geral analisar a influência da qualidade da água no solo e da água no solo, bem como a redução da qualidade da água na água de água, a fim de avaliar a qualidade da água de água, a fim de avaliar a qualidade da água de água

--- No contexto brasileiro,
No contexto brasileiro, a partir da década de 1970, a partir da década de 1980, a partir de 1990, a partir de 1990, a partir da década de 1980, a partir da década de 1980, a partir da década de 1980, a partir da década de
```

`runs/moe_totais_sem_aux/amostras.txt`:

```
--- Nos últimos anos,
Nos últimos anos, a partir da década de 1980, a partir da década de 1980, a partir de então, a partir de uma análise de dados, a partir de uma análise de dados, a partir de dados, a fim de identificar os dados coletados, a partir

--- Este trabalho tem como objetivo
Este trabalho tem como objetivo geral analisar a importância da formação de professores de Língua Portuguesa no ensino fundamental II, como também a formação docente na escola, a partir da formação docente, a partir da formação docente, a partir da formação docente, a partir da formação docente, a partir

--- No contexto brasileiro,
No contexto brasileiro, a partir da década de 1980, a partir da década de 1980, a partir da década de 1980, a partir da década de 1980, a partir da década de 1980, a partir da década de 1980, a partir da década de 1980, a
```

`runs/rope/amostras.txt`:

```
--- Nos últimos anos,
Nos últimos anos, a utilização de técnicas de sensoriamento remoto, como a técnica de controle de sistemas de controle de sistemas de controle de sistemas de controle de sistemas de controle de sistemas de controle de sistemas de controle de sistemas de controle de sistemas de controle de sistemas de controle de

--- Este trabalho tem como objetivo
Este trabalho tem como objetivo geral analisar a percepção dos estudantes universitários em relação ao ensino de literatura infantil e a importância da ludicidade na formação de professores de Língua Portuguesa no ensino de Língua Portuguesa.

1.1 Objetivos

1.1.1 Objetivo Geral

Avaliar

--- No contexto brasileiro,
No contexto brasileiro, a educação é um dos principais desafios enfrentados pelos professores, pois é uma prática que se torna um desafio para a formação de professores, pois, a escola é um espaço de aprendizagem que se torna um espaço de aprendizagem mais significativo e que seja capaz de promover
```

## 6. O que o `analise.md` de cada MoE mostra

| | Treino 2 | Treino 3 | Ablação |
|---|---|---|---|
| Colapso (critério) | não | não | sim, nas 4 camadas |
| Entropia da carga do val no fim (camadas 0 a 3) | 0,993; 0,999; 0,998; 0,999 | 0,997; 0,999; 0,999; 0,998 | 0,791; 0,508; 0,167; 0,378 |
| Pares com lift ≥ 2 (tipo de token) | 22 | 26 | 20 |
| Pares além do vocabulário: centro / área do centro / macroárea | 28 / 9 / 12 | 41 / 14 / 19 | 105 / 40 / 48 |
| NMI máxima entre área e especialista | 0,0046 | 0,0076 | 0,0031 |

Exemplos de especialistas, pelos tokens de maior lift (1ª escolha):
- treino 3, camada 0, especialista 7: palavras funcionais (' da', ' de', ' do', ' a'), lift 3,52;
- treino 3, camada 2, especialista 5: citações e números (lifts 7,61 e 6,24; 'T', ' W', 'OS', ' 2024');
- treino 3, camada 1, especialista 2: pontuação ('),', '.,', ');'), lift 4,60;
- treino 2, camada 2, especialista 6: números e nomes de lugar (' Areia', ' Recife', ' 1930', ' 2005'), lift 9,11 em
  número;
- treino 2, camada 3, especialista 1: palavras funcionais (' Neste', ' Essas', 'Nesse'), lift 3,20.

Na ablação, os lifts mais altos (20,8 em número e 12,9 em citação) vêm de especialistas quase vazios, com 0,2% e 0,05%
dos tokens. Os desvios por área, de até 8,6, vêm do mesmo efeito: com tão poucos tokens, esses números pesam pouco.

## 7. Extrapolação do RoPE

| Contexto | val_loss | ppl | BPB | Δ sobre o contexto 256 | Previsto (H-RoPE) | Veredito |
|---|---|---|---|---|---|---|
| 256 | 3,8707 | 47,97 | 1,1164 | — | 4,015 a 4,105 (BPB 1,158 a 1,184) | melhor que o previsto, fora do intervalo |
| 512 | 4,2298 | 68,71 | 1,2200 | +0,3592 | +0,03 a +0,6 | dentro |
| 1024 | 4,6420 | 103,75 | 1,3389 | +0,7714 | +0,25 a +1,5 | dentro |

Origem: linhas `loss`, `perplexidade` e `bpb` de `runs/rope/evaluate_val_ctx<N>.txt`. O contexto 256 repete o
`evaluate_val.txt` e a última linha do `log.csv`. Nos três contextos, as janelas cobrem os mesmos 1.575.936 tokens e
7.882.503 bytes do val. Para comparar: o vanilla em 256 tem 4,1155 (BPB 1,1871) e não roda acima de 256.

## 8. Conferência compile × eager dos MoE (para as Limitações)

- `runs/conferencia_etapa2.txt`, da `conferir_compile` do `benchmark.py` (mesmo lote e mesmos pesos, sem dropout, sob
  autocast fp16 e com a loss total, aux incluída): a loss compilada difere da eager em 2,4e-5 (treino 2) e 2,0e-5
  (treino 3 e ablação), abaixo do limite de 1e-3. O pior gradiente relativo,
  ‖g_comp − g_eager‖ / ‖g_eager‖ por tensor, fica em 1,59e-2, 1,31e-2 e 1,30e-2, acima do limite de 1e-2 que a
  conferência usava.
- `runs/conferencia_etapa2_diagnostico.txt`, com o modelo recém-inicializado e o 1º lote: no pior tensor, o eager em
  fp16 difere do fp32 em 1,13e-2 (treino 2) e 1,47e-2 (treino 3), e o compilado difere do fp32 em 1,60e-2 e 1,42e-2. No
  vanilla, compilado contra eager dá 5,5e-4, e eager contra fp32, 7,1e-4. Os tensores que mais se afastam são
  especialistas e roteadores das camadas 2 e 3. Leitura: o eager em fp16 erra tanto quanto o compilado contra o fp32.
  O programa é o `diagnostico_conferencia.py` (README, seção 2).

## 9. Figuras e tabelas prontas

- `runs/comparacao/curvas.png`: loss de treino e de validação, LR e norma do gradiente das seis execuções, com o RoPE.
- `runs/moe_ativos/analise/utilizacao.png`, `runs/moe_totais/analise/utilizacao.png` e
  `runs/moe_totais_sem_aux/analise/utilizacao.png`: a utilização dos especialistas ao longo do treino.
- `runs/vanilla/curvas.png`: as curvas do Treino 1.
- `runs/benchmark/benchmark.csv` e `runs/benchmark_2/benchmark.csv`: o benchmark das otimizações. A tabela das duas
  passadas está no README, seção 9.
