[Voltar ao README](../README.md) · [Etapa anterior](06-comprimento.md)

# 07 · Reprodução e rastreabilidade

A revisão-base dos experimentos é [`75531aa`](https://github.com/peo5/char-transformer-compression/tree/75531aa7092dd7aa0e8b30bc442466169ac3985d). O relatório usa os registros dessa revisão. Os pontos suplementares de n-gramas vieram da apresentação do grupo e estão descritos na [etapa 02](02-referencias.md). Os experimentos com GPU são execuções históricas documentadas pelos logs.

## Reconstruir a documentação dos experimentos

Com Python, NumPy e Matplotlib no ambiente atual, execute na raiz:

```bash
python3 src/figures.py results figures
bash src/make_results.sh
python3 docs/relatorio/gerar_figuras.py
```

O primeiro comando gera as figuras de `RESULTS.md`. O segundo reescreve o trecho gerado de `RESULTS.md`. O terceiro produz as figuras vetoriais do PDF acadêmico a partir dos resultados existentes e dos pontos da apresentação. O relatório em LaTeX usa as figuras já incluídas e é compilado na [pasta do relatório](relatorio/).

## Executar novamente os experimentos

Requisitos: Linux com utilitários GNU, `uv`, Python 3.11, `curl`, `gzip`, `xz`, `zstd`, `bc`, GPU NVIDIA e driver compatível com o PyTorch/CUDA selecionado em `src/setup.sh`. Reserve espaço para os Parquet, o corpus intermediário e os checkpoints. Os logs originais foram produzidos em uma RTX 3060 de 12 GB.

```bash
bash src/setup.sh
bash src/download.sh
.venv/bin/python src/prepare_data.py raw data
mkdir -p reexecucao
cp data/stats.json reexecucao/stats.json
.venv/bin/python src/ngram_entropy.py data reexecucao/ngram.json
bash src/compressors.sh data > reexecucao/compressors.tsv
bash src/run_gpu.sh > reexecucao/run_gpu.log 2>&1
.venv/bin/python src/mdl.py runs reexecucao/mdl.json
mkdir -p reexecucao/runs/eval reexecucao/runs/coder
cp runs/*.log.json runs/lid.json reexecucao/runs/
cp runs/eval/summary.json reexecucao/runs/eval/
cp runs/coder/*.json reexecucao/runs/coder/
.venv/bin/python src/figures.py reexecucao reexecucao/figures
python3 src/tables.py reexecucao > reexecucao/tabelas.md
```

`run_gpu.sh` reutiliza arquivos existentes em `runs/`. Para uma execução nova, use uma cópia de trabalho com essa pasta vazia. Os arrays `.npy` por posição são produzidos durante a avaliação e usados por `lid.py`. Cuidado ao transportar só o resumo JSON para `runs/eval/`, pois a rotina pode entender que as respectivas avaliações já foram feitas.

### Verificação opcional no text8

```bash
bash src/text8_data.sh data
.venv/bin/python src/train.py text8 1M data reexecucao/runs_text8
```

O último split do text8, salvo como `val.txt` para compatibilidade com `train.py`, é avaliado com o checkpoint final. O resultado histórico está no [log versionado](../results/runs_text8/text8_1M.log.json).

## Índice de evidências

| Resultado | Script | Fonte versionada |
|---|---|---|
| Dimensões das partições | [prepare_data.py](../src/prepare_data.py) | [stats.json](../results/stats.json) |
| Entropia empírica por contexto | [ngram_entropy.py](../src/ngram_entropy.py) | [ngram.json](../results/ngram.json) |
| Arquivos dos compressores clássicos | [compressors.sh](../src/compressors.sh) | [compressors.tsv](../results/compressors.tsv) |
| Treinamento e prequential | [train.py](../src/train.py) | [Logs por modelo](../results/runs/) |
| Desempenho por contexto e entre línguas | [evaluate.py](../src/evaluate.py) | [summary.json](../results/runs/eval/summary.json) |
| Codificação e ida e volta | [coder.py](../src/coder.py) | [JSONs por modelo](../results/runs/coder/) |
| Classificação por tamanho do trecho | [lid.py](../src/lid.py) | [lid.json](../results/runs/lid.json) |
| Descrição em duas partes | [mdl.py](../src/mdl.py) | [mdl.json](../results/mdl.json) |
| N-gramas suplementares | Apresentação da equipe | [Pontos extraídos da apresentação](dados/apresentacao_ngram.json) |

Os JSONs registram a receita e os agregados suficientes para reconstituir as tabelas. Os pesos e arquivos comprimidos requerem reexecução. Versões de bibliotecas, hardware e kernels podem afetar números exatos, sobretudo se a decodificação ocorrer em outro ambiente.
