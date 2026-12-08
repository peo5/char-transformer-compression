[Voltar ao README](../README.md) · [Próxima etapa: entropia e referências](02-referencias.md)

# 01 · Corpus e protocolo experimental

O objetivo é comparar preditores e compressores sobre o mesmo tipo de entrada. A unidade experimental de separação é o artigo, e a unidade de custo é o caractere do texto preparado.

## Construção dos dados

1. [Baixar](../src/download.sh) os Parquet do dump de 1º de novembro de 2023. O português usa os seis arquivos disponíveis. O inglês usa os arquivos 0, 8, 16, 24, 32 e 40, de um total de 41.
2. [Normalizar](../src/prepare_data.py) cada artigo. O código converte variantes de aspas e hífens, aplica NFKD, converte para minúsculas, mantém apenas o alfabeto do experimento e consolida espaços. Uma linha vazia separa artigos.
3. Eliminar artigos com menos de 2.000 caracteres. Um hash do texto com todos os dígitos substituídos por zero elimina duplicatas exatas e textos que só mudam nos números.
4. Ordenar por MD5 de `idioma:id`. Atribuir artigos inteiros em sequência ao teste, à validação e ao treino, truncando o último artigo de cada conjunto ao atingir o orçamento. O restante desse artigo é descartado.

| Quantidade | Português | Inglês |
|---|---:|---:|
| Artigos lidos | 1.112.246 | 937.729 |
| Descartados por comprimento | 813.669 | 514.174 |
| Descartados como duplicatas | 12 | 2 |
| Mantidos antes dos cortes finais | 298.565 | 423.553 |
| Artigos no treino | 59.490 | 57.191 |
| Artigos na validação | 778 | 748 |
| Artigos no teste | 1.449 | 1.521 |

Em cada idioma, foram preparados 400.000.000 caracteres de treino, 5.000.000 de validação e 10.000.000 de teste. Os números completos estão em [stats.json](../results/stats.json).

## Alfabeto e comparabilidade

O alfabeto contém 26 letras, 10 dígitos, espaço, quebra de linha e 11 sinais de pontuação. Como os símbolos finais são ASCII, um caractere ocupa um byte no arquivo de entrada. Por exemplo, `Informação` vira `informacao`. A recuperação exata vale para a entrada normalizada do codificador. A transformação do dump para esse alfabeto descarta acentos e outros caracteres.

A divisão protege contra a repetição do mesmo artigo entre conjuntos. Trechos e fórmulas recorrentes ainda podem ocorrer em artigos diferentes. Os corpora têm tamanhos iguais depois do corte, mas as Wikipédias têm cobertura e composição próprias. Diferenças de bpc entre os dois testes dependem dos textos selecionados, da normalização e dos preditores.

**Código e registros.** [Download](../src/download.sh) · [Preparação](../src/prepare_data.py) · [Contagens](../results/stats.json)
