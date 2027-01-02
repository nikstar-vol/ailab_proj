"""Console summaries and the historical Markdown log format."""

import shutil

import numpy as np

from ai.preprocessing.q1_preprocessing import ROOT


def record_experiment(title, settings, metrics):
    """Append aggregate results without reading earlier entries."""
    rendered = metrics.to_string(float_format=lambda value: f"{value:.3f}")
    table = "\n".join(line.rstrip() for line in rendered.splitlines())
    entry = f"\n## {title}\n\n{settings}\n\n```text\n{table}\n```\n"
    with (ROOT / "docs/experiments.md").open("a", encoding="utf-8") as log:
        log.write(entry)
    print(table)


def print_loss_chart(history):
    """Plot every epoch on one loss scale, allowing multiple epochs per column."""
    width = min(len(history), max(1, shutil.get_terminal_size().columns - 12))
    height = 10
    columns = np.linspace(0, width - 1, len(history)).round().astype(int)
    peak = history[["Train", "Validation"]].to_numpy().max() or 1.0
    chart = np.zeros((height + 1, width), dtype=int)
    for key, mark in (("Train", 1), ("Validation", 2)):
        levels = (history[key].to_numpy() / peak * height).round().astype(int)
        np.bitwise_or.at(chart, (levels, columns), mark)

    print("Loss by epoch   T = train   V = validation   * = both")
    for level in range(height, -1, -1):
        line = "".join(" TV*"[mark] for mark in chart[level])
        print(f"{peak * level / height:8.4f} |{line}")
    print(" " * 10 + "-" * width)
    best = history.Validation.to_numpy().argmin()
    print(" " * (10 + columns[best]) + "^")
    print(f"Epochs 1–{len(history)}   ^ minimum validation loss at epoch {best + 1}", flush=True)
