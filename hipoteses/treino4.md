# Hipótese pré-registrada do treino 4 (RoPE)

Gravado em 2026-12-14 às 14:48 (UTC−3), antes de qualquer execução do treino 4. O commit deste arquivo, feito pelo
usuário antes da rodada, é a prova do pré-registro. Depois dele, o arquivo não muda (um adendo vai em
`hipoteses/treino4-adendo1.md`). É a hipótese do RoPE no artigo.

**A modificação** (enunciado, p. 3): RoPE no lugar do embedding posicional aprendido, com treino em contexto 256 e
avaliação em 512 e 1024. A `configs/rope.toml` é a `vanilla.toml` mais `rope = true`: mesmo pipeline, mesmo cronograma
(`peak_lr = 6.4e-3`, ajustado só no vanilla), mesma seed e mesmos lotes. O modelo perde o `pos_emb` e fica com
11.348.480 parâmetros (65.536 a menos). Em cada camada, queries e keys giram com base 10.000 e head_dim 64. A
referência é o Treino 1 oficial (`runs/vanilla/`), com val_loss 4,1155 (BPB 1,1871). O vanilla não roda acima de 256
tokens, porque o `pos_emb` tem 256 posições.

**As medidas.** O `evaluate.py --contexto N` roda no val com N = 256, 512 e 1024 (`runs/rope/evaluate_val_ctx<N>.txt`).
As janelas não se sobrepõem e cobrem os mesmos 1.575.936 tokens nos três contextos; muda só o contexto que cada token
vê. Numa janela de 512, as posições 0 a 255 veem o mesmo que no contexto 256, e só as posições 256 a 511 passam do
treino. Numa janela de 1024, passam 3/4 das posições. Com os mesmos tokens e bytes, BPB = 0,28844 × val_loss nos três
contextos e no vanilla. Empate: |Δval_loss| < 0,01, o critério da Etapa 2.

## H-RoPE. O RoPE é melhor em 256 e não extrapola

**(a) Em 256, o RoPE fica melhor que o vanilla:** val_loss entre 4,015 e 4,105, de 0,01 a 0,10 abaixo do vanilla
(BPB entre 1,158 e 1,184).

- Fontes: no RoFormer (Su et al., 2021, §4.2.3 e Fig. 3), o modelo com RoPE converge mais rápido que o BERT. O
  artigo mostra só curvas da loss de treino, sem números; na Fig. 3, a loss MLM de treino do RoFormer termina ~0,14
  abaixo da do BERT (leitura da figura). No blog da EleutherAI (Biderman et al., 2021, "Rotary Embeddings: A
  Relative Revolution"), o rotary termina 0,050 abaixo do embedding absoluto aprendido com 125M parâmetros (OWT2) e
  0,067 abaixo com 1,4B (Pile); com 1,4B, converge ~30% mais rápido.
- Conta: pela lei L(N, D) de Kaplan et al. (2020, eq. 1.5, constantes da Tabela 2), com os 3.156.480 parâmetros sem
  embeddings e cabeça e os 27,4 M tokens, convergir de 5% a 50% mais rápido equivale a treinar com 1,05 a 1,5 vez os
  tokens, e a loss cairia de 0,013 a 0,100.

**(b) Acima de 256, a loss sobe, e sobe mais em 1024.** Sobre a val_loss do próprio RoPE em 256, a subida fica entre
+0,03 e +0,6 em 512 e entre +0,25 e +1,5 em 1024.

- Fonte: o RoFormer não avalia nenhum modelo além do contexto do treino. No ALiBi (Press et al., 2022, Tabelas 2 a 4:
  WikiText-103, avaliação sem sobreposição, como aqui), a perplexidade do rotary treinado com L tokens sobe de +5,0%
  a +61% em ~2L (de +0,05 a +0,48 de loss). Em ~4L, sobe +44% com L = 3.072 e +129% com L = 1.024 (+0,36 e +0,83 de
  loss). Com L = 512 não há linha em 4L; a subida é de +30% em 3L e de +57% em 4,9L.
- O modelo daqui tem 11 M parâmetros, contra 247 M, e treinou com bem menos tokens. Por isso os intervalos são mais
  largos que os do ALiBi, dos dois lados.

Refutam a parte (a): empate com o vanilla, RoPE pior que ele ou treino que diverge (critério de `hipoteses/etapa2.md`;
não há LR de reserva). Refutam a parte (b): loss em 512 menos de 0,03 acima da de 256, loss em 1024 que não passa a de
512 ou qualquer subida fora do intervalo.
