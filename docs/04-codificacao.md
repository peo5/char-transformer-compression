[Voltar ao README](../README.md) · [Etapa anterior](03-transformer.md) · [Próxima etapa](05-linguas.md)

# 04 · Da entropia cruzada ao arquivo

## Por que os comprimentos somam

Para o próximo caractere observado, $-\log_2 q_i(x_i)$ é o custo ideal correspondente à probabilidade atribuída pelo modelo. Se ele prevê um símbolo com 90%, o custo é 0,152 bit. Se o símbolo observado tinha 10%, custa 3,322 bits. A fração de bit pertence à conta de comprimento ideal da sequência.

A probabilidade atribuída ao texto é o produto das probabilidades condicionais. O logaritmo transforma esse produto em soma, de modo que $-\log_2 Q(x_{1:N})=\sum_i-\log_2q_i(x_i)$. Dividir a soma pelo número de alvos dá a loss em bpc. Assim, $N\cdot\mathrm{loss}_{\rm bpc}$ é exatamente a soma para as mesmas probabilidades e alvos. A aproximação aparece ao compará-la com o tamanho físico de um arquivo.

O codificador começa em $[0,1)$, subdivide o intervalo de acordo com a distribuição e fica com a parte do símbolo observado. Num exemplo com $q(a)=0,75$ e $q(b)=0,25$, o primeiro `a` escolhe $[0,0{,}75)$, e um `b` seguinte com a mesma distribuição escolhe $[0{,}5625,0{,}75)$. A largura é $0,1875=0,75\cdot0,25$. O prefixo binário `101` representa $[0{,}625,0{,}75)$, inteiramente dentro do intervalo final. Com o comprimento conhecido, o receptor repete as partições para recuperar `ab`.

## Implementação e medidas

O [codificador](../src/coder.py) usa registradores de 32 bits no esquema de [Witten, Neal e Cleary](https://doi.org/10.1145/214762.214771). Cada distribuição é convertida em frequências inteiras com soma 65.536: inicia em $1+\lfloor q(a)(65.536-49)\rfloor$ e o restante é atribuído ao símbolo mais provável. Isso mantém todos os símbolos codificáveis. A referência ideal da tabela já usa a distribuição quantizada.

O primeiro milhão de caracteres de cada teste é dividido em 512 fluxos contíguos. A janela deslizante contém até 256 símbolos disponíveis, com uma quebra de linha inicial para cada fluxo. Codificador e decodificador usam a mesma rotina de inferência em float32, com algoritmos determinísticos e TF32 desativado. Precisam reconstruir as mesmas frequências inteiras. O cabeçalho armazena o número de caracteres em 8 bytes e o tamanho de cada fluxo em 4 bytes.

| Modelo | Bytes | Real (bpc) | Ideal (bpc) | Diferença (bpc) | Codifica / decodifica (s) | Ida e volta |
|---|---:|---:|---:|---:|---:|---|
| PT 0,1M | 298.837 | 2,3907 | 2,3719 | 0,01881 | 123 / 131 | OK |
| EN 0,1M | 304.167 | 2,4333 | 2,4146 | 0,01876 | 124 / 131 | OK |
| PT 1M | 223.354 | 1,7868 | 1,7681 | 0,01878 | 395 / 402 | OK |
| EN 1M | 226.502 | 1,8120 | 1,7934 | 0,01866 | 398 / 401 | OK |
| PT 10M | 186.210 | 1,4897 | 1,4709 | 0,01875 | 2.287 / 2.272 | OK |
| EN 10M | 189.510 | 1,5161 | 1,4972 | 0,01884 | 2.288 / 1.571 | OK |

O cabeçalho de 2.056 bytes contribui com 0,016448 bpc, cerca de 87% a 88% da diferença. O restante inclui o encerramento dos fluxos, o preenchimento para completar bytes e o efeito da aritmética inteira. Os logs não medem esses componentes separadamente. A verificação compara os IDs decodificados com os IDs de origem, equivalentes aos bytes no alfabeto normalizado. O formato depende do checkpoint, da configuração e de inferência compatível com a do emissor. O custo de envio do checkpoint é calculado na [etapa 06](06-comprimento.md).

Os valores com janela deslizante no primeiro 1 MB e os bpc das janelas reiniciadas no teste completo usam textos, contextos e distribuições de codificação diferentes. A prova experimental da aproximação vem da comparação real–ideal dentro de cada linha.

**Código e registros.** [Codificação](../src/coder.py) · [Resultados dos seis arquivos](../results/runs/coder/)
