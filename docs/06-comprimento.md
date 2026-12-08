[Voltar ao README](../README.md) · [Etapa anterior](05-linguas.md) · [Próxima etapa](07-reproducao.md)

# 06 · Quanto custa descrever o modelo e o texto?

Um bitstream comprimido com um transformer exige que o receptor consiga reproduzir suas distribuições. A comparação depende de como essa informação chega ao decodificador.

| Regime | Cálculo | Corpus de referência |
|---|---|---|
| Modelo compartilhado | Loss média com o modelo final disponível | Janelas de teste |
| Duas partes · teste | $r_{\rm teste}+32P/N_{\rm teste}$ | 9.999.872 alvos de teste |
| Duas partes · treino | $r_{\rm val}+32P/N_{\rm treino}$ | 399.998.976 alvos de treino, com taxa de validação como aproximação |
| Prequential | Soma das losses pré-atualização, dividida pelo número de alvos | 399.998.976 alvos de treino |

Aqui $P$ é o número de parâmetros. A conta $32P$ trata cada peso como um número de 32 bits, sem cabeçalhos, arquitetura ou compactação adicional de parâmetros. O resultado de duas partes para o treino usa a loss de validação como proxy. Uma época pode produzir sobreajuste, e medir a loss do modelo final diretamente no treino daria outra quantidade.

| Modelo | Compartilhado | Duas partes · teste | Duas partes · treino (proxy) | Prequential |
|---|---:|---:|---:|---:|
| PT 0,1M | 2,3695 | 2,7625 | 2,4153 | 2,5225 |
| EN 0,1M | 2,4288 | 2,8217 | 2,4351 | 2,5998 |
| PT 1M | 1,7994 | 5,1178 | 1,8982 | 1,9694 |
| EN 1M | 1,8498 | 5,1681 | 1,9524 | 2,0166 |
| PT 10M | 1,5227 | 33,4516 | 2,3268 | 1,6780 |
| EN 10M | 1,5589 | 33,4878 | 2,3631 | 1,7368 |

Com 10M, os pesos somam 319.284.768 bits (39,91 MB decimais). Este é o custo fixo responsável pela inversão no teste de 10 MB. A fórmula $N^*=32P/(r_{\rm xz}-r_{\rm teste})$, quando o denominador é positivo, estima a quantidade de dados necessária para compensar o envio. Ela dá **≈ 82M / 99M caracteres** para 1M e **≈ 468M / 509M** para 10M em PT/EN. As taxas do xz e do transformer são mantidas constantes nessa extrapolação. Não houve teste nos volumes projetados.

No prequential, cada lote é pontuado com o modelo existente antes da atualização. Um código executável exigiria que o receptor decodificasse o lote, reconstruísse a atualização e mantivesse a sincronização dos estados. A ordem embaralhada, os caracteres que iniciam janelas, a cobertura do lote final e a receita de treino também precisam ser tratadas. Os números são somas de losses registradas, e o projeto gerou arquivos somente com o modelo treinado e compartilhado. A comparação com o xz no teste usa outro texto e outro orçamento, portanto não substitui uma medição direta de códigos completos sobre a mesma entrada.

**Código e registros.** [Cálculo de duas partes](../src/mdl.py) · [Loss pré-atualização](../src/train.py) · [Tabela original](../results/mdl.json) · [Blier e Ollivier (2018)](https://arxiv.org/abs/1802.07044)
