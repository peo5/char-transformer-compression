# Compressão é previsão

**MAE0552 · Introdução à Teoria da Informação · IME–USP · 2026**

Se o próximo caractere era provável, quantos bits precisamos para registrá-lo? Treinamos seis transformers de caractere do zero na Wikipédia em português e inglês. Medimos quanto custa representar texto com as probabilidades aprendidas, geramos arquivos com um codificador aritmético e verificamos se a descompressão recupera o texto normalizado.

[Relatório final em PDF (5 páginas de texto)](docs/relatorio/relatorio.pdf) · [Fontes LaTeX](docs/relatorio/) · [Resultados completos](RESULTS.md) · [Reprodução](docs/07-reproducao.md)

## Pergunta e métrica

O modelo atribui uma probabilidade $q_i(x_i)$ ao símbolo que aparece na posição $i$, dado o contexto disponível. Seu custo ideal é $-\log_2 q_i(x_i)$. A média desses custos é a entropia cruzada empírica em **bits por caractere (bpc)**. Um codificador aritmético usa a distribuição para produzir um arquivo com comprimento próximo à soma desses custos. Para um arquivo real de $B$ bytes e $N$ caracteres de entrada, o custo é $8B/N$.

As duas Wikipédias foram normalizadas para o mesmo alfabeto ASCII de 49 símbolos. A referência uniforme é $\log_2 49\approx5{,}61$ bpc. Os modelos foram treinados em arquivos de 400 milhões de caracteres por idioma, com 5 milhões reservados para validação e 10 milhões para teste. A divisão é por artigo.

## Resultados principais

| Método | Português (bpc) | Inglês (bpc) | O que foi medido |
|---|---:|---:|---|
| gzip `-9` | 2,891 | 2,872 | Arquivo de teste comprimido |
| xz `-9e` | 2,205 | 2,186 | Arquivo de teste comprimido |
| zstd `-19 --long=27` | 2,237 | 2,218 | Arquivo de teste comprimido |
| Transformer 0,1M | 2,370 | 2,429 | Entropia cruzada, modelo compartilhado |
| Transformer 1M | 1,799 | 1,850 | Entropia cruzada, modelo compartilhado |
| **Transformer 10M** | **1,523** | **1,559** | Entropia cruzada, modelo compartilhado |

O modelo de 10M reduziu o custo estimado em **30,9% em português e 28,7% em inglês** frente ao xz. Os modelos de 1M também ficaram abaixo dessa referência. Na codificação de 1 milhão de caracteres por língua, as seis configurações recuperaram todos os símbolos e os arquivos ficaram entre **0,01866 e 0,01884 bpc** acima do ideal calculado com as frequências do codificador. Ao incluir o envio dos pesos de 10M para descrever o teste, o custo estimado subiu para **33,45 e 33,49 bpc**.

## Relatórios por etapa

| Etapa | O que a análise explica | Evidência |
|---|---|---|
| [01 · Corpus e protocolo](docs/01-corpus.md) | Seleção da Wikipédia, normalização, separação por artigo e unidade de medida | [Estatísticas do corpus](results/stats.json) |
| [02 · Entropia e referências clássicas](docs/02-referencias.md) | Referência uniforme, entropia condicional por n-gramas, efeito amostral e comparação com compressores | [Contagens](results/ngram.json) · [Compressores](results/compressors.tsv) |
| [03 · Transformer e avaliação](docs/03-transformer.md) | Arquitetura causal, treinamento, conversão de nats em bits, curvas e efeito da posição | [Avaliação no teste](results/runs/eval/summary.json) |
| [04 · Arquivo e descompressão](docs/04-codificacao.md) | Derivação do comprimento, codificação aritmética, quantização, cabeçalho e teste de ida e volta | [Registros do codificador](results/runs/coder/) |
| [05 · Transferência entre línguas](docs/05-linguas.md) | Assimetria da penalidade, diagnóstico de confiança e identificação por razão de verossimilhanças | [Avaliação cruzada](results/runs/eval/summary.json) · [Identificação](results/runs/lid.json) |
| [06 · Comprimento de descrição](docs/06-comprimento.md) | Modelo compartilhado, código de duas partes, prequential e amortização dos pesos | [Custos calculados](results/mdl.json) |
| [07 · Reprodução e rastreabilidade](docs/07-reproducao.md) | Comandos, dependências e relação entre scripts, logs, tabelas e figuras | [Código experimental](src/) · [Resultados completos](RESULTS.md) |

## Como reproduzir

A [reconstrução das tabelas e figuras](docs/07-reproducao.md#reconstruir-a-documentação-dos-experimentos) pode ser feita com os resultados versionados, sem baixar o corpus nem treinar. A [execução completa](docs/07-reproducao.md#executar-novamente-os-experimentos) usa Linux, CUDA, Python 3.11 e os utilitários de linha de comando descritos no protocolo. Os pesos, textos e bitstreams não estão versionados.

## Equipe e créditos

Emily Kathrin Ribeiro Silva, Gustavo Ribeiro Bernardo, Lucas Maia Fontes Pineiro, Matheus Ramos de Oliveira Queiroz e Pedro Matheus Simões Ferreira. Docente da disciplina, Prof. Eduardo Jordão Neves.

O corpus vem de [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), versões de 1º de novembro de 2023. A verificação complementar usa o [text8](https://mattmahoney.net/dc/textdata.html). O código, a execução dos experimentos e a redação original de `RESULTS.md` tiveram auxílio do Claude (Anthropic). O relatório final e os relatórios parciais foram preparados com auxílio do ChatGPT, com base nos registros experimentais e na apresentação da equipe. O código segue a [licença MIT](LICENSE).
