[Voltar ao README](../README.md) · [Etapa anterior](04-codificacao.md) · [Próxima etapa](06-comprimento.md)

# 05 · Transferência, confiança e identificação de língua

## Quanto custa usar o modelo da outra língua?

Para cada contexto, se $P$ é a distribuição da fonte e $Q$ a distribuição usada no código, então $H(P,Q)=H(P)+D_{\mathrm{KL}}(P\Vert Q)$. Ao manter o mesmo texto e trocar o modelo, o termo da fonte se cancela. A diferença observada estima uma **diferença de divergências** para dois preditores ajustados. A distribuição verdadeira da língua de origem permanece desconhecida.

| Tamanho | PT com PT | PT com EN | Excesso PT | EN com EN | EN com PT | Excesso EN |
|---|---:|---:|---:|---:|---:|---:|
| 0,1M | 2,3695 | 4,0239 | +1,6544 | 2,4288 | 3,4774 | +1,0486 |
| 1M | 1,7994 | 3,4297 | +1,6303 | 1,8498 | 2,7362 | +0,8864 |
| 10M | 1,5227 | 3,0479 | +1,5252 | 1,5589 | 2,3112 | +0,7523 |

A penalidade é maior em português nas três configurações. A teoria permite assimetria, enquanto sua direção depende dos modelos e corpora. Uma execução por configuração, manutenção desigual das Wikipédias e o pré-processamento impedem atribuir o padrão a uma propriedade intrínseca das línguas.

## O modelo prevê o seu próprio custo?

Em cada posição calculamos $H(Q_i)$ a partir das 49 probabilidades e comparamos sua média com o custo observado $-\log_2 q_i(x_i)$. Na própria língua, as diferenças absolutas entre as médias ficaram até 0,025 bpc. No modelo EN de 10M aplicado a PT, a entropia média foi 2,6711 bpc e o custo realizado, 3,0479 bpc. As distribuições declararam menos incerteza do que o custo observado, um sinal agregado de excesso de confiança. Médias próximas podem esconder erros opostos em classes ou faixas de probabilidade, portanto essa medida é insuficiente para estabelecer calibração completa.

## Identificação por verossimilhança

Para um trecho de língua conhecida A e uma rival B, a diferença entre os custos acumulados é a log-razão $S_n=\sum_{i=1}^n\log_2(q_{A,i}(x_i)/q_{B,i}(x_i))$. O sinal indica qual modelo atribui maior probabilidade à sequência. O script conta empate como erro para cada língua. Em cada teste, 19.531 janelas estimam a média $D$ e o desvio $\sigma$ dos incrementos. As 19.531 restantes produzem as taxas observadas.

Para 10M, os seguintes comprimentos foram obtidos. O travessão indica que o limiar não foi atingido até 256 alvos.

| Texto | Erro-alvo | Heurística de Stein | Aproximação normal | Primeiro $n$ observado |
|---|---:|---:|---:|---:|
| PT | 10% | 2,2 | 3,7 | 7 |
| EN | 10% | 4,4 | 7,6 | 6 |
| PT | 1% | 4,3 | 12,3 | — |
| EN | 1% | 8,8 | 24,9 | 101 |
| PT | 0,1% | 6,5 | 21,7 | — |
| EN | 0,1% | 13,3 | 43,9 | — |

![Taxa de erro empírica e estimativas de comprimento](../figures/language_id.png)

O lema de Chernoff–Stein descreve o expoente assintótico ótimo do erro de tipo II com controle do erro de tipo I sob hipóteses simples i.i.d. O classificador usa dois modelos estimados, contexto dependente e limiar zero. $\log_2(1/\varepsilon)/D$ é, neste protocolo, uma referência heurística. A aproximação normal $(z_{1-\varepsilon}\sigma/D)^2$ supõe incrementos independentes com média e variância estáveis. Há dependências de contexto e de assunto. A 256 alvos, as taxas para 10M são 1,36% em PT e 0,61% em EN. Exemplos relatados dos erros do 0,1M incluem listas de anos e citações em português dentro de artigos em inglês.

**Código e registros.** [Avaliação pareada](../src/evaluate.py) · [Classificação](../src/lid.py) · [Entropia e loss](../results/runs/eval/summary.json) · [Erros por comprimento](../results/runs/lid.json)
