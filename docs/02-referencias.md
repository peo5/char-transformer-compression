[Voltar ao README](../README.md) · [Etapa anterior](01-corpus.md) · [Próxima etapa](03-transformer.md)

# 02 · Entropia e referências sem rede neural

## Entropia condicional por contagens

Uma distribuição uniforme sobre 49 símbolos cobra $\log_2 49\simeq5{,}615$ bits por símbolo quando codifica sequências. Em um código binário de largura fixa por símbolo, seriam necessários 6 bits. Quando alguns caracteres são mais frequentes, a entropia marginal cai. Quando o contexto revela regularidades adicionais, a entropia condicional diminui.

Para um contexto de $k$ caracteres, a regra da cadeia escreve $H(X_{k+1}\mid X_{1:k})=H(X_{1:k+1})-H(X_{1:k})$. O [script de contagem](../src/ngram_entropy.py) aproxima cada entropia de bloco pelas frequências de n-gramas sobrepostos nos primeiros 10M ou 100M de caracteres de treino. As contagens de blocos de tamanhos diferentes têm bordas levemente diferentes. O valor é uma estimativa plug-in no trecho de contagem. Em contextos raros, pode cair artificialmente, pois um contexto visto uma única vez parece ter continuação certa.

| Contexto $k$ | PT · 10M | PT · 100M | EN · 10M | EN · 100M |
|---:|---:|---:|---:|---:|
| 0 | 4,335 | 4,337 | 4,461 | 4,470 |
| 1 | 3,512 | 3,516 | 3,624 | 3,631 |
| 2 | 3,048 | 3,062 | 3,079 | 3,098 |
| 3 | 2,532 | 2,577 | 2,496 | 2,548 |
| 4 | 2,042 | 2,143 | 1,990 | 2,104 |
| 5 | 1,656 | 1,818 | 1,611 | 1,791 |

![Estimativas de entropia condicional e referências](../figures/entropy_ladder.png)

## Compressores de uso geral

Usamos os arquivos inteiros de teste. Como cada arquivo contém 10 milhões de caracteres, o custo é $8B/10^7$, com $B$ igual ao número de bytes efetivamente emitidos.

| Compressor | PT · bytes | PT · bpc | EN · bytes | EN · bpc |
|---|---:|---:|---:|---:|
| gzip `-9` | 3.614.182 | 2,891 | 3.589.601 | 2,872 |
| xz `-9e` | 2.756.368 | 2,205 | 2.731.952 | 2,186 |
| zstd `-19 --long=27` | 2.796.722 | 2,237 | 2.772.562 | 2,218 |

O xz foi a menor referência clássica entre as três configurações executadas. A comparação com a entropia cruzada do transformer é uma comparação de taxas. As hipóteses de custo dos pesos são explicitadas na [etapa 06](06-comprimento.md).

## Resultado complementar da apresentação

Os [pontos extraídos da apresentação](dados/apresentacao_ngram.json) registram curvas estimadas no trecho de contagem e no teste para $k=0,\ldots,8$ e tamanhos de contagem de 1M a 400M. Com 400M e $k=8$, aparecem 1,724 bpc no teste em português e 1,737 em inglês, frente a 1,279 e 1,269 no próprio trecho de ajuste. No contexto de oito caracteres, o transformer de 10M marca 1,850 e 1,878 bpc na avaliação por posição. Com até 256 caracteres de contexto, seu custo por posição cai para cerca de 1,445 e 1,468 bpc. A comparação de posição é descritiva, pois as curvas agregam alvos de maneiras diferentes.

O script versionado calcula somente a estimativa plug-in até $k=5$. A apresentação indica outro arquivo de origem, `results/ngram_heldout.json`, ausente da revisão analisada. As curvas suplementares documentam o que foi exibido, com suavização e tratamento de contextos ausentes sem confirmação pelo código disponível.

**Código e registros.** [N-gramas](../src/ngram_entropy.py) · [Compressores](../src/compressors.sh) · [Contagens](../results/ngram.json) · [Tamanhos de arquivos](../results/compressors.tsv)
