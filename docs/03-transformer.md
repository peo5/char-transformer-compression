[Voltar ao README](../README.md) · [Etapa anterior](02-referencias.md) · [Próxima etapa](04-codificacao.md)

# 03 · Transformer e avaliação probabilística

## Do caractere à distribuição

Um caractere corresponde a um token entre 49. O modelo soma embeddings de símbolos e posições aprendidas. Os blocos usam atenção causal multicabeças, conexões residuais, normalização por camada e uma rede de duas camadas com expansão $4d$ e GELU. A projeção final produz 49 logits, convertidos em probabilidades via softmax. A máscara causal restringe cada posição aos caracteres disponíveis para quem decodifica.

| Tamanho | Parâmetros | Camadas | Dimensão | Cabeças | Tempo por língua | VRAM de pico |
|---|---:|---:|---:|---:|---:|---:|
| 0,1M | 122.801 | 2 | 64 | 4 | ≈ 5 min | ≈ 0,17 GB |
| 1M | 1.036.977 | 5 | 128 | 4 | ≈ 16 min | ≈ 0,51 GB |
| 10M | 9.977.649 | 8 | 320 | 8 | ≈ 82 min | ≈ 1,82 GB |

## Treino e teste

Cada combinação de tamanho e língua foi treinada por uma época, com semente 0, lotes de 64 janelas, AdamW, aquecimento de 500 passos e decaimento cosseno. As taxas nominais foram 0,003, 0,002 e 0,001, respectivamente. O forward de treino usa autocast bf16. A função de perda usa logits float32 e divide a entropia cruzada em nats por $\ln 2$ para obter bits. O último lote incompleto é descartado. Os logs registram 24.414 atualizações e 399.998.976 caracteres-alvo por modelo.

No teste em float32, a janela começa com um caractere conhecido. Uma entrada de 256 prevê os 256 caracteres deslocados em uma posição. Janelas de 257 caracteres têm passo 256 e compartilham apenas o caractere de fronteira, com alvos distintos. São 9.999.872 alvos por língua. O contexto recomeça a cada janela.

| Tamanho | Validação PT | Validação EN | Teste PT | Teste EN |
|---|---:|---:|---:|---:|
| 0,1M | 2,4055 | 2,4253 | 2,3695 | 2,4288 |
| 1M | 1,8153 | 1,8694 | 1,7994 | 1,8498 |
| 10M | 1,5286 | 1,5649 | 1,5227 | 1,5589 |

![Curvas de treino e validação](../figures/training_curves.png)

A perda da curva de treino é pré-atualização, agregada em intervalos de 200 lotes. A validação periódica usa 2.048 janelas e a validação final usa 4.999.936 alvos. No teste em português, aumentar de 0,1M para 1M reduz o custo em 0,5701 bpc. De 1M para 10M, o ganho é 0,2767 bpc. Dimensão, número de camadas e cabeças variam juntos, então a comparação é da família de configurações.

![Entropia cruzada e entropia predita por posição](../figures/loss_by_position.png)

No modelo PT de 10M, a primeira posição custa 3,497 bpc, a décima 1,765 e a última 1,445. Para 0,1M, a décima posição custa 2,391 e a última 2,363. As posições levam a médias sobre conjuntos de alvos distintos, de modo que a curva descreve a avaliação implementada.

**Verificação complementar.** No [text8](https://mattmahoney.net/dc/textdata.html), o modelo de 1M obteve 1,8741 bpc no split de teste. O [script](../src/text8_data.sh) coloca esse split em `val.txt`, usado pela rotina final de avaliação. São 90M caracteres de treino e 27 símbolos observados, mas a cabeça continua com 49 saídas. É uma verificação de funcionamento em outro corpus.

**Código e registros.** [Modelo](../src/model.py) · [Treino](../src/train.py) · [Avaliação](../src/evaluate.py) · [Logs](../results/runs/) · [text8](../results/runs_text8/text8_1M.log.json)
