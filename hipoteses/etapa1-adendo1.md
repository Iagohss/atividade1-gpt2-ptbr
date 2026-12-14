# Adendo 1 às hipóteses da Etapa 1

Gravado em 2026-12-14 às 01:56 (UTC−3), depois da 1ª ida à GPU e antes da 2ª. O `hipoteses/etapa1.md` não
muda. Este adendo foi escrito já com os resultados da 1ª ida (`runs/`) e vale só para a 2ª.

## Por que há uma 2ª ida

- **Varredura.** Pelo critério da seção 3 de `hipoteses/etapa1.md`, o melhor foi o 3,2e-3, a ponta da grade:
  val_loss final de 4,1811, contra 4,4226 (1,6e-3), 4,8172 (8e-4) e 5,3668 (4e-4), em
  `runs/peak_<valor>/evaluate_val.txt`. Nenhuma das quatro execuções teve NaN, divergência ou loss subindo no
  fim. A regra da A6 pede mais um ponto antes da escolha. (O vencedor previsto era o 1,6e-3.)
- **Decisão do usuário (2026-12-14):** rodar dois pontos de uma vez, 6,4e-3 e 1,28e-2, e não só o 6,4e-3. Se só
  o 6,4e-3 rodasse e vencesse, ele viraria a nova ponta, e a escolha pediria uma 3ª ida. O critério de escolha
  não muda.
- **Benchmark.** Na 1ª passada, o clock do SM caiu de 1.335/1.245 MHz (antes/depois da janela do C0) para
  690/615 MHz no C4, uma queda de mais de 10%. O protocolo da Fase B pede uma 2ª passada do mesmo benchmark, em
  `runs/benchmark_2/`. Só contam os ganhos que se repetem nas duas.

## Varredura: 6,4e-3 e 1,28e-2

- **Conta.** Com x = log2(peak_lr / 4e-4) = 0, 1, 2 e 3, a val_loss final cai 0,550, 0,395 e 0,241. As segundas
  diferenças são quase constantes (0,155 e 0,153), então uma parábola em x descreve os quatro pontos. Estendida
  com a mesma segunda diferença (0,154), ela dá ~4,09 para o 6,4e-3 (x = 4) e ~4,16 para o 1,28e-2 (x = 5). O
  mínimo dela fica perto de 6,7e-3.
- **Por que a curva real deve subir mais cedo que a parábola.** Primeiro, o weight decay é acoplado ao LR: no
  AdamW do PyTorch, os pesos com decay encolhem lr × 0,1 por passo. Somado no cronograma (~837,5 × peak_lr), só
  o decay encolhe esses pesos em ~23% com 3,2e-3, ~41% com 6,4e-3 e ~66% com 1,28e-2. Segundo, o passo do Adam
  tem tamanho da ordem do lr em cada peso. Nas matrizes de 256 entradas, o desvio-padrão inicial é ~0,036
  (`nn.Linear`: uniforme em ±1/16), e o passo vale 9% dele com 3,2e-3, 18% com 6,4e-3 e 36% com 1,28e-2.
- **Previsões:**
  - Vencedor: o 6,4e-3, com val_loss final entre 4,06 e 4,16, pelo menos 0,01 abaixo do 3,2e-3. Chance: ~60%.
  - O 1,28e-2 termina sem NaN (chance de NaN ou divergência: ~15%) e fica pior que o 6,4e-3, com val_loss final
    entre 4,15 e 4,50.
  - Com 1,28e-2, a `train_loss` do log (média de 10 passos) sobe entre duas linhas consecutivas em algum ponto
    dos passos 90 a 300. Com 6,4e-3, como nos quatro primeiros valores, ela só desce nesse trecho, a val_loss
    cai nos 10 pontos de validação e o GradScaler não pula nenhum passo (a escala fica em 65.536).
- **Depois, pela regra:** se o melhor for o 6,4e-3 ou o 3,2e-3, ele está dentro da grade, e a Fase B pergunta
  qual `peak_lr` fica. Se o melhor for o 1,28e-2, ele é a nova ponta, e a regra pede mais um ponto (2,56e-2)
  numa 3ª ida.

## Benchmark, 2ª passada

- As razões que passaram da deriva entre os dois C0 na 1ª passada (6,1%) se repetem, cada uma a menos de 10% do
  valor da 1ª: C1/C0 = 1,70×, C2/C1 = 1,16× e C4/C3 = 2,31×. O C3/C2 (1,02×) continua abaixo da deriva entre os
  C0, ou seja, inconclusivo, entre 0,97× e 1,07×.
- A memória alocada de pico de cada configuração repete a da 1ª passada a menos de 1%: ela depende das formas e
  do código, não do clock.
- O clock do SM no C4 volta a ficar mais de 10% abaixo do clock no C0. Na 1ª passada, C1 a C4 rodaram quase à
  mesma temperatura (73–78 °C) e à mesma potência (63–67 W, perto do limite de 70 W da T4), mas só o C4 ficou em
  ~650 MHz. Com o compile, a GPU faz mais trabalho por ciclo (menos intervalos entre kernels), e no limite de
  potência o clock cai. A queda vem da configuração, não do aquecimento ao longo da passada.
