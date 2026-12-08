"""Gera as figuras do relatório a partir dos registros versionados."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[1]
RESULTS = ROOT / "results"
OUTPUT = REPORT / "figuras"
LANGUAGES = {"pt": "Português", "en": "Inglês"}
SIZES = ("0.1M", "1M", "10M")
COLORS = {"pt": "#126783", "en": "#9b451d"}
STYLES = {"0.1M": ":", "1M": "--", "10M": "-"}
NEUTRAL = "#5c6670"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": "#dce2e5",
    "legend.frameon": False,
    "pdf.fonttype": 42,
})


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def decimal(value, _):
    return f"{value:g}".replace(".", ",")


def rates(evaluation, compressors):
    labels = ["gzip", "xz", "zstd", "Transformer 0,1M", "Transformer 1M", "Transformer 10M"]
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for offset, (lang, language) in zip((-0.17, 0.17), LANGUAGES.items()):
        values = [8 * int(row["bytes"]) / int(row["chars"]) for row in compressors if row["lang"] == lang]
        values += [evaluation[f"{lang}_{size}_on_{lang}"]["bpc"] for size in SIZES]
        bars = ax.barh([i + offset for i in range(len(labels))], values, height=0.32,
                       label=language, color=COLORS[lang])
        ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in values], padding=4, fontsize=8)
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlim=(0, 3.2), xlabel="Bits por caractere (bpc)")
    ax.invert_yaxis()
    ax.yaxis.grid(False)
    ax.xaxis.set_major_formatter(FuncFormatter(decimal))
    ax.legend(loc="lower right")
    save(fig, "taxas")


def context(evaluation, ngrams):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True, layout="constrained")
    for ax, (lang, language) in zip(axes, LANGUAGES.items()):
        for size in SIZES:
            row = evaluation[f"{lang}_{size}_on_{lang}"]
            ax.plot(range(1, 257), row["bpc_by_position"], STYLES[size], color=COLORS[lang],
                    label=f"Transformer {size.replace('.', ',')}")
        row = ngrams[lang]["400M"]
        ax.plot(range(1, 9), row["out"][1:], "s-", ms=3.2, color="#26734d", label="N-gramas no teste")
        ax.plot(range(1, 9), row["in"][1:], "s--", ms=3.2, color=NEUTRAL, label="N-gramas no ajuste")
        ax.set(title=language, xscale="log", xlabel="Caracteres de contexto")
        ax.set_xticks([1, 2, 4, 8, 32, 128, 256], labels=["1", "2", "4", "8", "32", "128", "256"])
    axes[0].set_ylabel("Taxa por posição (bpc)")
    axes[0].yaxis.set_major_formatter(FuncFormatter(decimal))
    axes[1].legend(fontsize=8)
    save(fig, "contexto")


def learning():
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True, layout="constrained")
    for ax, (lang, language) in zip(axes, LANGUAGES.items()):
        for size in SIZES:
            log = load_json(RESULTS / f"runs/{lang}_{size}.log.json")
            steps = [row[1] / 1e6 for row in log["curve"]]
            loss = [row[2] for row in log["curve"]]
            ax.plot(steps, loss, STYLES[size], color=COLORS[lang], label=size.replace(".", ","))
            val = log["val_curve"]
            ax.scatter([row[1] / 1e6 for row in val], [row[2] for row in val],
                       s=13, edgecolors=COLORS[lang], facecolors="white", zorder=4)
        ax.set(title=language, xscale="log", xlabel="Alvos de treino processados (milhões)")
        ax.set_xticks([4, 10, 50, 100, 400], labels=["4", "10", "50", "100", "400"])
        ax.legend()
    axes[0].set_ylabel("Entropia cruzada (bpc)")
    axes[0].yaxis.set_major_formatter(FuncFormatter(decimal))
    save(fig, "treino")


def classification(results):
    fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
    for lang, language in LANGUAGES.items():
        other = "en" if lang == "pt" else "pt"
        error = results[f"10M_{lang}_vs_{other}"]["error_by_n"]
        ax.plot(range(1, 257), error, color=COLORS[lang], label=language)
    for threshold in (0.1, 0.01, 0.001):
        ax.axhline(threshold, linestyle=":", color=NEUTRAL, lw=0.9)
    ax.set(xscale="log", yscale="log", ylim=(0.0008, 1), xlabel="Caracteres-alvo no trecho",
           ylabel="Taxa de erro")
    ax.set_xticks([1, 4, 16, 64, 256], labels=["1", "4", "16", "64", "256"])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=None))
    ax.legend()
    save(fig, "identificacao")


def amortization(description, compressors):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.45), sharey=True, layout="constrained")
    scales = [10 ** (7 + 2 * i / 180) for i in range(181)]
    for ax, (lang, language) in zip(axes, LANGUAGES.items()):
        xz = next(row for row in compressors if row["lang"] == lang and row["compressor"] == "xz -9e")
        reference = 8 * int(xz["bytes"]) / int(xz["chars"])
        ax.axhline(reference, lw=1.15, color=NEUTRAL, label="xz no teste")
        for size in SIZES:
            row = description[f"{lang}_{size}"]
            rates = [row["shared"] + row["weights_bits"] / n for n in scales]
            ax.plot(scales, rates, STYLES[size], color=COLORS[lang], label=size.replace(".", ","))
        ax.set(title=language, xscale="log", ylim=(1.25, 7.5), xlabel="Caracteres (milhões)")
        ax.set_xticks([1e7, 3e7, 1e8, 3e8, 1e9], labels=["10", "30", "100", "300", "1.000"])
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Duas partes estimado (bpc)")
    save(fig, "amortizacao")



def context_summary(evaluation):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 1.60), sharey=True, layout="constrained")
    for ax, (lang, language) in zip(axes, LANGUAGES.items()):
        for size in SIZES:
            row = evaluation[f"{lang}_{size}_on_{lang}"]
            ax.plot(range(1, 257), row["bpc_by_position"], STYLES[size],
                    color=COLORS[lang], linewidth=1.4, label=size.replace(".", ","))
        ax.set(title=language, xscale="log")
        ax.set_xticks([1, 4, 16, 64, 256], labels=["1", "4", "16", "64", "256"])
        ax.tick_params(labelsize=8.5, length=2.5)
    axes[0].set_ylabel("Bits por caractere", fontsize=9)
    axes[0].yaxis.set_major_formatter(FuncFormatter(decimal))
    axes[1].legend(loc="upper right", ncol=3, fontsize=8, handletextpad=0.4, columnspacing=0.85)
    fig.supxlabel("Caracteres de contexto", fontsize=9)
    save(fig, "contexto-resumo")


def classification_summary(results):
    fig, ax = plt.subplots(figsize=(7.3, 1.62), layout="constrained")
    for (lang, language), style in zip(LANGUAGES.items(), ("-", "--")):
        other = "en" if lang == "pt" else "pt"
        result = results[f"10M_{lang}_vs_{other}"]
        error = result["error_by_n"]
        ax.plot(range(1, 257), error, style, color=COLORS[lang], lw=1.5, label=language)
        for key in ("0.1", "0.01"):
            position = result["eps"][key]["n_measured"]
            if position is not None:
                ax.plot(position, error[position - 1], "o", ms=3.7, color=COLORS[lang])
    for threshold in (0.1, 0.01):
        ax.axhline(threshold, linestyle=":", color=NEUTRAL, lw=0.85)
    ax.set(xscale="log", yscale="log", xlim=(1, 256), ylim=(0.0047, 1),
           xlabel="Caracteres-alvo no trecho", ylabel="Taxa de erro")
    ax.set_xticks([1, 4, 16, 64, 256], labels=["1", "4", "16", "64", "256"])
    ax.set_yticks([0.005, 0.01, 0.1, 1])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}".replace(".", ",") + "%"))
    ax.tick_params(labelsize=8.5, length=2.5)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    save(fig, "identificacao-resumo")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    evaluation = load_json(RESULTS / "runs/eval/summary.json")
    ngrams = load_json(REPORT.parent / "dados/apresentacao_ngram.json")
    with (RESULTS / "compressors.tsv").open(encoding="utf-8") as stream:
        compressors = list(csv.DictReader(stream, delimiter="\t"))
    rates(evaluation, compressors)
    context(evaluation, ngrams)
    learning()
    language_results = load_json(RESULTS / "runs/lid.json")
    classification(language_results)
    context_summary(evaluation)
    classification_summary(language_results)
    amortization(load_json(RESULTS / "mdl.json"), compressors)


if __name__ == "__main__":
    main()
