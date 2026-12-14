# Hipóteses pré-registradas da Etapa 2 (treinos 2 e 3: Mixture of Experts)

Gravado em 2026-12-14 às 12:30 (UTC−3), antes de qualquer execução dos MoE na GPU. O commit deste arquivo, feito
pelo usuário antes da rodada, é a prova do pré-registro. Depois dele, o arquivo não muda (um adendo vai em
`hipoteses/etapa2-adendo1.md`). São as 5 hipóteses do artigo.

**Pergunta** (enunciado, p. 3): o que um MoE ganha sobre o modelo denso, na mesma escala e com o mesmo orçamento?
Referência: o Treino 1 oficial (`runs/vanilla/`), com val_loss 4,1155 (BPB 1,1871), 213.840 tokens/s e memória de
pico de 1,466 GiB no treino e 2,174 GiB na execução. O mesmo orçamento: uma época de 27,4 M tokens, `peak_lr =
6.4e-3`, seed 123 e os mesmos lotes, numa T4 do Colab.

## Os modelos

O FFN de cada bloco vira uma camada MoE com E = 8 especialistas iguais ao FFN do livro (dimensão oculta h), um
roteador `Linear(256, 8)` em fp32, top-2 com os pesos renormalizados e despacho denso (os 8 especialistas calculam
todos os tokens, e a saída junta só os 2 escolhidos). A loss é ce + 0,01 · Σ_camadas aux, com
aux = E · Σ_i f_i · P_i: f_i é a fração dos tokens cuja 1ª escolha é i, e P_i, a probabilidade média do roteador para i.

| Execução | h | Parâmetros totais | Ativos por token | FLOPs/token executados |
|---|---|---|---|---|
| vanilla | 1.024 (denso) | 11.414.016 | 11.414.016 | 15.532.032 |
| treino 2: mesmos ativos | 512 | 17.733.120 | 11.423.232 | 28.131.328 |
| treino 3: mesmos totais | 128 | 11.429.376 | 9.847.296 | 15.548.416 |
| ablação: treino 3 sem a aux | 128 | 11.429.376 | 9.847.296 | 15.548.416 |

## Critérios (decididos pelo usuário em 2026-12-14)

- **Empate:** |Δval_loss| < 0,01.
- **Divergência:** o `train.py` para por loss não finita, alguma val_loss é NaN ou inf, ou a val_loss de 100% fica
  acima da menor val_loss da execução. Se o treino 2 ou o 3 divergir, ele roda de novo com `peak_lr = 3.2e-3` (e
  depois 1.6e-3), como desvio declarado, com o vanilla do mesmo LR como controle.
- **Colapso:** numa camada, a entropia normalizada da carga do val fica abaixo de 0,5, ou algum f_i abaixo de 0,01, em
  2 pontos de validação seguidos. Sem npz (execução que parou por loss não finita), o veredito sai do `moe.csv` pela
  mesma função; com menos de 2 pontos de validação, não há veredito.
- **Especialização por tipo de token:** algum especialista, em alguma camada, com lift = P(categoria | e)/P(categoria)
  ≥ 2, pela 1ª escolha, numa categoria com ≥ 1% dos tokens do val. Cada token recebe a 1ª categoria que valer:
  citação "(AUTOR, ano)" (regex `REGEX_CITACAO`), número, pontuação, palavra funcional (lista `PALAVRAS_FUNCIONAIS`,
  83 palavras) e outros. A regex, a lista e a contagem mínima dos tokens de maior lift (50 ocorrências) estão no
  `analisar_moe.py` deste mesmo commit. Taxas-base no val: citação 2,10%, número 1,52%, pontuação 10,67%, palavra
  funcional 27,89%.
- **Especialização por área, além do vocabulário:** |P(e|c)/P_esperado(e|c) − 1| ≥ 0,1 em algum par cuja área tem
  ≥ 20 documentos, com P_esperado(e|c) = Σ_tok P(tok|c) · P(e|tok) (o controle é repetido só com os tokens que aparecem
  em ≥ 3 centros). Áreas: os 11 centros, o agrupamento dos centros homogêneos e as macroáreas por curso
  (`configs/macroareas_curso.csv`).

## As 5 hipóteses

**H1. Com os mesmos parâmetros ativos, o MoE é melhor que o vanilla.** O treino 2 termina com val_loss entre 4,055 e
4,105 (0,01 a 0,06 abaixo do vanilla). Conta: pela lei de Kaplan et al. (2020, eq. 1.5, com as constantes da Tabela 2),
um modelo denso com 1,5× os parâmetros ativos do treino 2, ou com todos os totais, teria de 0,031 a 0,069 a menos.
Um MoE vale menos que um denso do mesmo total (Clark et al., 2022), e aqui cada especialista vê só ~1/4 dos tokens
numa única época: por isso o intervalo fica abaixo da conta.

**H2. Com os mesmos parâmetros totais, o MoE é pior que o vanilla.** O treino 3, com 1/4 do FFN ativo por token,
termina com val_loss entre 4,135 e 4,195 (0,02 a 0,08 acima do vanilla). Conta: a mesma lei, com um modelo denso
entre os ativos e 1,5× os ativos do treino 3, dá de 0,026 a 0,071 a mais.

**H3. "Mesmos parâmetros ativos" não é "mesmo custo" na prática.** Com o despacho denso, os ativos iguais não viram
tokens/s iguais. Contra o vanilla da mesma sessão:

| Medida | Treino 2 | Treino 3 |
|---|---|---|
| tokens/s (razão MoE/vanilla) | 0,48 a 0,62 | 0,80 a 0,95 |
| memória de pico do treino | 1,9 a 2,5 GiB | 1,47 a 1,70 GiB |
| memória de pico da execução | 2,25 a 2,55 GiB | 2,17 a 2,30 GiB |
| tempo de parede (razão MoE/vanilla) | 1,6 a 2,2 | 1,1 a 1,45 |

Conta: o treino 2 executa 1,81× os FLOPs do vanilla e guarda para o backward a pré-ativação dos 8 especialistas, 4×
a do FFN do vanilla (128 MiB em fp16 por camada). O treino 3 executa os mesmos FLOPs do vanilla, mas em GEMMs menores.

**H4. A loss auxiliar evita o colapso; sem ela, a carga desbalanceia.** Com a aux, os treinos 2 e 3 treinam com o
`peak_lr` do vanilla sem divergir e sem colapso: a entropia normalizada da carga fica ≥ 0,90 em todas as camadas e em
todos os pontos de validação. Sem a aux (a ablação), no fim a pior camada fica pelo menos 0,1 abaixo da mesma camada
do treino 3; o colapso pelo critério é provável (~60%), e a val_loss fica entre 0,01 abaixo e 0,04 acima da do treino
3. Fontes: Shazeer et al. (2017, §4: "This imbalance is self-reinforcing"); Switch Transformer (§2.2).

**H5. Os especialistas se especializam por tipo de token, e não por área.** Há especialização por tipo de token pelo
critério, mais forte nas categorias raras (números e citações). Por área, a razão bruta P(e|c)/P(e) se afasta de 1
por ≥ 0,1 em algum par, mas, depois do controle pelo vocabulário, nenhum par passa do critério, nos três agrupamentos.
Fontes: ST-MoE (Zoph et al., 2022, §7.1 e Tabela 13: especialistas de pontuação, de números e de nomes próprios);
Mixtral (Jiang et al., 2024, §5: "we do not observe obvious patterns in the assignment of experts based on the
topic").

## Conferências (não são hipóteses)

- O vanilla rodado de novo na mesma sessão (`runs/vanilla_etapa2/`) fica a menos de 0,01 da val_loss oficial: mesmo
  código (os grafos são idênticos aos da Etapa 1), seed e lotes.
- As contagens das k escolhas no `roteamento_val.npz` são iguais à carga do val na última linha do `moe.csv`.
- Kaplan et al. estimam a variação da loss entre seeds em ~0,02: com uma seed só, diferenças entre 0,01 e 0,02 pedem
  apoio na forma das curvas.
