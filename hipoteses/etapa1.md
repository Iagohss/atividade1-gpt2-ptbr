# Hipóteses pré-registradas da Etapa 1 (treino 1: vanilla com treino otimizado)

Gravado em 2026-12-12 às 11:45 (UTC−3), antes de qualquer execução na GPU. Depois da rodada, este arquivo não
muda; um ponto extra da varredura entra num adendo datado (`hipoteses/etapa1-adendo1.md`).

Escala: config base (lote B = 64, contexto T = 256, d = 256, 4 cabeças de 64, 4 camadas, vocabulário V = 16.000,
FFN de 1.024), na T4 (sm75: 65 TFLOPS em fp16 com tensor cores, 8,1 TFLOPS em fp32, 320 GB/s de pico). Nas
contas, a banda efetiva vai de 200 a 250 GB/s, as GEMMs em fp32 rodam a 3–6 TFLOPS (a T4 baixa o clock sob
carga) e em fp16 a 20–35 TFLOPS. Esses quatro números não são conferíveis sem a GPU.

## 1. Benchmark (C0 → C4, 200 passos medidos por configuração)

### Contas comuns

- **Tokens por passo:** N = 64 × 256 = 16.384.
- **GEMMs:** no forward, cada token custa 2 FLOPs por peso das matrizes (Q, K, V, out_proj, FFN e cabeça),
  mais QKᵀ e AV na atenção; o treino custa 3 vezes o forward. Por passo, 0,763 TFLOP. A cabeça de saída é
  52,7% do forward, e a atenção, 6,8% (3,4% com o desconto causal). Em fp32, as GEMMs levam de 127 a 254 ms
  por passo; em fp16, de 22 a 38 ms.
- **Autocast na CUDA** (conferido no dispatcher do torch 2.15 e em `include/ATen/autocast_mode.h`): Linear,
  matmul e SDPA rodam em fp16; `softmax`, `pow`, `layer_norm` e `nll_loss` rodam em fp32. A
  `cross_entropy` não tem regra própria: ela chama a `log_softmax` com o dtype da entrada, que fica em fp16 (a
  regra `fp32_set_opt_dtype` não troca um dtype já dado), e só o `nll_loss` sobe para fp32, com uma cópia fp32
  dos log-probs.
- **Operações limitadas por banda** no eager com autocast (bytes lidos e escritos por elemento; o backward de
  uma operação elementwise lê a entrada guardada e o gradiente e escreve um gradiente, ~2 vezes o forward):
  - GELU do livro: 9 kernels sobre 64 × 256 × 1.024 = 16,8 M elementos por camada, com o `pow` em fp32. São
    70 B por elemento no forward (4 do `0.5 * x`, 6 do cast e 8 do `pow`, 8 da multiplicação por 0,044715,
    10 da soma fp16 + fp32, 8 da multiplicação pela constante, 8 da `tanh`, 8 do `1 +` e 10 do produto
    final). Com o backward, ~14,1 GB por passo.
  - Cross-entropy sobre os logits (64 × 256 × 16.000 = 262 M elementos): `log_softmax` em fp16 (lê os logits
    de 1 a 3 vezes, conforme a linha caiba ou não na memória compartilhada, e escreve 0,5 GiB), cópia fp32
    dos log-probs para o `nll_loss` (1 GiB) e, no backward, o gradiente fp32 do `nll_loss` (zeros + scatter),
    o cast para fp16 e o backward da `log_softmax` em fp16. De 26 a 32 B por elemento: de 6,8 a 8,4 GB.
  - Atenção do livro (16,8 M elementos por camada): `masked_fill_`, divisão por √64, softmax com saída fp32
    (um kernel só, de entrada fp16), dropout em fp32 e cast para fp16 no forward (29 B por elemento); os
    backwards correspondentes (33 B). Ao todo, ~4,2 GB por passo.
  - LayerNorm do livro (9 normas, 4,2 M elementos cada, em fp32): média, variância, subtração, divisão,
    `scale` e `shift`, 40 B por elemento no forward: ~4,5 GB por passo com o backward.
  - Outros: AdamW foreach (0,94 GB), `unscale_` e clip (0,23), casts das entradas das Linear (0,8 no forward e
    1,2 no backward: o autocast faz 3 cópias fp16 da mesma saída da LayerNorm para Q, K e V, porque o cache de
    casts só vale para pesos), cópias de Q, Kᵀ e V que o `matmul` 4D faz (0,4), resíduos (0,9), dropouts (0,4)
    e embeddings (0,1): ~5,1 GB.
  - Total do C1: de 34,7 a 36,3 GB por passo, de 139 a 181 ms. No C0, tudo em fp32 e sem os casts: de 33,5 a
    36,7 GB, de 134 a 183 ms. O fp16 quase não muda o tráfego de memória.
- **Âncora do "antes":** o treino de referência do professor (fp32, modelo do livro, AdamW padrão) fez 1.675
  passos em 19,3 min, ~40% deles em avaliação: 19,3 × 60 × 0,6 / 1.675 = 0,415 s por passo de treino, ou
  ~39.500 tokens/s.

### H1. fp16 com GradScaler (C1 contra C0)

- C0 = GEMMs em fp32 + tráfego = (127 a 254) + (134 a 183) ms: de 261 a 438 ms por passo (37 a 63 mil
  tokens/s), com a âncora de 415 ms perto do topo da faixa.
- C1 = GEMMs em fp16 + tráfego = (22 a 38) + (139 a 181) ms: de 161 a 220 ms por passo.
- **Previsão:** C1 entre 1,5× e 2,3× os tokens/s de C0 (cerca de 1,8×; os extremos saem das combinações de
  GEMM e banda rápidas ou lentas). O fp16 acelera as GEMMs de 5 a 7 vezes, mas elas são só metade do tempo do
  C0, e o tráfego de memória fica igual.
- **Memória:** o pico alocado de C1 fica entre 75% e 90% do de C0 (conta: 0,83), longe da metade. O pico
  acontece no backward da cross-entropy, com todas as ativações guardadas vivas. No C0: ativações de 664 MiB
  por camada (2.724 MiB no total), mais 3.000 MiB da cross-entropy em fp32 (a saída da `log_softmax` e dois
  gradientes do tamanho dos logits) e 131 MiB de pesos e momentos: 5,7 GiB. No C1: 536 MiB por camada
  (2.204 MiB), mais 2.500 MiB da cross-entropy (log-probs fp16, a cópia fp32 e o gradiente fp32 do
  `nll_loss`) e 131 MiB: 4,7 GiB. A GELU e a LayerNorm do livro continuam guardando intermediários em fp32, e
  o fluxo residual fica em fp32.

### H2. SDPA, backend memory-efficient na T4 (C2 contra C1)

- **Memória:** o pico alocado cai de 0,35 a 0,50 GiB (conta: 0,41). Sob autocast, a atenção do livro guarda
  para o backward, por camada, a saída da softmax em fp32 (64 × 4 × 256 × 256 × 4 B = 64 MiB), a máscara do
  dropout (16 MiB), a cópia fp16 dos pesos de atenção que entra no produto por V (32 MiB) e as cópias de Q, Kᵀ
  e V do `matmul` (24 MiB), mais a cópia do contexto para a `out_proj` (8 MiB): 144 MiB. O kernel
  memory-efficient guarda Q, K, V, a saída e o logsumexp por linha (O(T)), 40 MiB com a cópia do contexto, e
  recomputa os blocos no backward. A diferença é de 104 MiB por camada.
- **Tempo:** C2 entre 1,04× e 1,15× os tokens/s de C1 (conta: ~1,1×). Pela fração de FLOPs (~3,4%), o ganho
  seria de 1 a 2%. O que conta é o tráfego que sai: ~4,2 GB por passo da atenção do livro mais ~0,35 GB das
  cópias, de 18 a 23 ms, mais 1,5 a 2,6 ms das GEMMs de QKᵀ e AV (51,5 GFLOP), contra 4 a 6 ms dos kernels
  fundidos. Sobram de 14 a 21 ms num passo de 161 a 220 ms.

### H3. AdamW fused (C3 contra C2)

- **Tempo:** C3 entre 1,00× e 1,05× os tokens/s de C2 (conta: ~1,02×). O AdamW foreach faz ~10 passadas
  separadas sobre os 11,4 M parâmetros (~82 B por parâmetro, 0,94 GB); o fused faz uma (~28 B por parâmetro,
  0,32 GB). Ganham-se de 2,5 a 3,1 ms, mais ~1 ms da bolha de uma sincronização a menos por passo.
- **Sincronizações** (perfil de 10 passos; `cudaStreamSynchronize` é a medida de sincronização com a GPU):
  - `cudaStreamSynchronize`: do C2 para o C3, cai exatamente 10 (1 por passo), e não some. Em C1 e C2, o
    `scaler.step` com o otimizador não fused lê o `found_inf` com `.item()` a cada passo; o fused recebe o
    `found_inf` no próprio kernel. Sobram pelo menos 2 por passo em todas as configurações: as cópias do lote
    de entrada e do alvo, porque `.to(dispositivo)` sem `non_blocking` faz `cudaMemcpyAsync` seguido de
    `cudaStreamSynchronize` (`memcpy_and_sync`, `c10/cuda/CUDAFunctions.h`). O C0 tem 10 a menos que o C1
    (não tem GradScaler).
  - `aten::item`: do C2 para o C3, cai 1.150 (115 por passo), e não é só sincronização. No foreach, o
    contador de passos de cada parâmetro fica na CPU, e `_get_value` o lê com `.item()` duas vezes por
    parâmetro (`torch/optim/adam.py`, linhas 773 e 776): 2 × 57 tensores = 114 leituras por passo, sem
    sincronizar a GPU. A 115ª é a do `found_inf`, que sincroniza. No fused, o contador fica na GPU.
- **Memória:** o pico de C3 fica a ±0,05 GiB do de C2 (o estado do otimizador é o mesmo).

### H4. torch.compile da função de perda (C4 contra C3)

- **Tempo:** C4 entre 1,7× e 3,7× os tokens/s de C3 (conta: ~2,6×). No C3 sobram de 30 a 31 GB por passo
  de tráfego limitado por banda, e o Inductor funde as cadeias elementwise e de redução que o compõem. A GELU
  vira ~1 kernel no forward e ~1 no backward (de ~14 GB para ~0,7 GB). A LayerNorm vira um kernel de redução,
  com o resíduo, o dropout e o cast vizinhos (de ~4,5 GB para ~0,7 GB). A cross-entropy lê os logits fp16 sem
  materializar a `log_softmax` nem a cópia fp32 e escreve o gradiente direto em fp16 (de ~7,6 GB para
  ~1,9 GB). Sobram ~4,5 GB: de 27 a 34 ms, contando kernels a 2/3 da banda efetiva. Somam-se as GEMMs (22 a
  38 ms) e o SDPA (4 a 6 ms): C4 de 53 a 78 ms por passo, contra C3 de 144 a 194 ms. As GEMMs continuam no
  cuBLAS porque o compile roda no modo padrão, sem max-autotune: só com max-autotune o Inductor tenta
  templates Triton de GEMM, e mesmo assim a T4 ficaria de fora, por ter 40 SMs, menos que os 68 de
  `is_big_gpu`. Se os kernels do Triton na T4 rodarem a 1/3 da banda, o C4/C3 cai para ~1,8×, o limite de
  baixo da faixa.
- **Memória:** o pico alocado cai de 1,5 a 3,2 GiB (conta: 2,7). A cross-entropy compilada mantém no pico
  ~1 GiB (os logits fp16 guardados e o gradiente fp16), contra 2,5 GiB no eager: −1,5 GiB. O particionador do
  AOTAutograd recomputa no backward os intermediários fp32 da GELU (−0,9 GiB nas 4 camadas) e da LayerNorm do
  livro (−0,3 GiB) em vez de guardá-los, e o Inductor faz um só cast da saída da LayerNorm para Q, K e V.
  Pico previsto do C4: ~1,6 GiB.
- **Compilação:** o 1º passo do C4, com o cache do Inductor frio, leva de 60 a 180 s na CPU do Colab.
- **Conferência:** passa (|Δloss| ≤ 1e-3 e pior ‖g_comp − g_eager‖ / ‖g_eager‖ ≤ 1e-2). Na GPU, o eager
  arredonda os log-probs para fp16 antes do `nll_loss`, e o Inductor elimina o par de casts fp16 → fp32
  (`emulate_precision_casts` desligado): erro de 2 a 3e-3 por token, ~2e-5 na média dos 16.384 tokens, bem
  abaixo de 1e-3. Os gradientes diferem só pela ordem das reduções e pelos arredondamentos em fp16, da ordem
  de 1e-3. A conferência em CPU (da ordem de 1e-6 e 1e-3) roda outra receita de autocast e só mostra que o
  código da conferência funciona; não é evidência para a GPU.

### H5. Ordem dos ganhos de tempo

**Previsão:** C4/C3 > C1/C0 > C2/C1 > C3/C2. São os ganhos marginais na ordem cumulativa C0 → C4: o do
compile (~2,6×) é medido em cima de fp16, SDPA e fused, e o do fp16 (~1,8×), sobre o C0. Com d = 256, as
GEMMs (o que o fp16 acelera) pesam pouco, e ~26 dos ~31 GB de tráfego que sobram no C3 só o compile elimina.
A previsão diverge da expectativa inicial do desenho da etapa ("o fp16 deve dar o maior ganho de tempo"). O
fp16 fica na frente se a T4 rodar as GEMMs em fp32 bem abaixo de 3 TFLOPS ou se os kernels do Triton na T4
ficarem longe da banda. A T4 está fora da lista oficial de hardware do Triton (cc 8.0+), embora o PyTorch
aceite cc ≥ 7.0.

### H6. Backends do SDPA, perfil e deriva

- **Sonda dos backends**, nos dois casos (treino em fp16 com dropout e backward; validação em fp32):
  FLASH_ATTENTION falha com "No available kernel" e um aviso de que o Flash só suporta [sm80, sm121] e a GPU
  é sm 7.5; CUDNN_ATTENTION também falha (exige sm80+); EFFICIENT_ATTENTION e MATH rodam.
- **Perfil do C2:** a linha "ops e kernels de atenção" traz `aten::_scaled_dot_product_efficient_attention`,
  `aten::_efficient_attention_forward` e `aten::_efficient_attention_backward`, com os kernels
  `fmha_cutlassF` e `fmha_cutlassB`, e nenhuma op de Flash.
- **Deriva:** os tokens/s do C0 repetido no fim ficam a menos de 5% dos do C0 inicial.

## 2. Varredura de `peak_lr` (4e-4, 8e-4, 1,6e-3 e 3,2e-3)

- **Vencedor previsto: 1,6e-3.**
  - O "baby GPT" do nanoGPT (6 camadas, d = 384, ~10,7 M parâmetros, o mesmo lote de 64 × 256 tokens) usa
    1e-3, com `min_lr` de 1e-4 e 100 passos de warmup. Ressalvas: lá o vocabulário é de 65 caracteres (quase
    todos os parâmetros estão nos blocos; aqui os blocos têm 3,2 M e o embedding e a cabeça, 8,2 M), o
    treino tem 5.000 passos e o `beta2` é 0,99 (aqui, 0,999).
  - O nosso modelo é mais estreito (d = 256). Com o Adam, o LR que as matrizes internas toleram cresce quando
    a largura diminui (no μP, o LR dessas matrizes escala com 1/largura), então o ótimo deve ficar acima de
    1e-3.
  - Uma época de só 1.675 passos premia um LR mais alto: com 4e-4, o cosseno decai antes de o modelo andar.
    O treino de referência do professor, com 4e-4 constante, chegou a 4,90 de val_loss (em 5 lotes).
  - Com pre-LN, 83 passos de warmup, clip a partir do passo 83 e GradScaler, 3,2e-3 deve treinar, mas com loss
    final pior que 1,6e-3: o passo do Adam fica mais ruidoso, e o weight decay acoplado ao LR (no AdamW do
    PyTorch, os pesos encolhem lr × 0,1 por passo) encolhe os pesos em ~23% ao longo da época, contra ~12%
    com 1,6e-3.
- **Ordem prevista da val_loss final:** 1,6e-3 < 8e-4 < 3,2e-3 < 4e-4. O 1,6e-3 fica mais de 0,01 à frente do
  8e-4 (a regra de empate não se aplica), e o 4e-4 fica pelo menos 0,1 atrás do melhor.
- **Divergência:** nenhum valor chega a NaN. Com 3,2e-3, a `train_loss` do log (média de 10 passos) sobe entre
  duas linhas consecutivas em algum ponto entre os passos 90 e 300; com os outros três valores, ela só desce
  nesse trecho.
- **Nível (estimativa grosseira):** a val_loss final do melhor fica entre 4,3 e 4,8, ou seja, BPB de validação
  entre 1,24 e 1,38 (BPB = loss / (ln 2 × 5,0018 bytes por token da validação) = loss / 3,467).
- **Ponta da grade:** dou ~25% de chance de o melhor ser 3,2e-3. Nesse caso, a regra da A6 pede mais um ponto
  (6,4e-3) antes da escolha.

## 3. Critério de escolha da varredura (decidido pelo usuário em 2026-12-12)

O `peak_lr` escolhido é o da menor `val_loss` no passo final (100%). Uma execução com NaN, divergência ou loss
subindo no fim fica fora. Se as duas melhores diferirem menos de 0,01, fica o menor `peak_lr`. O mesmo
critério define o "melhor" na regra da ponta da grade: se o melhor cair na ponta, a Fase B pede mais um ponto
antes de decidir. O `peak_lr` escolhido vale também para os treinos 2–4 (mesmo cronograma): ajustá-lo só no
vanilla favorece o vanilla nas comparações, e isso vai para as limitações do artigo.
