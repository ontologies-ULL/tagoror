from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


class ResultPlotter:
    """
    Draws charts from data that is ALREADY summarized. It knows nothing about logs,
    spans or QueryRecord: it receives plain dictionaries and writes PNG files.
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

    def plot_duration(self, summary: dict[str, dict]) -> Path:
        """Mean time per call. Solid bar = all calls; hatched bar = without the model-loading time."""
        models = list(summary)
        colors = self._model_colors(models)
        width = 0.38
        fig, ax = plt.subplots(figsize=(8, 5))

        for i, model in enumerate(models):
            all_calls = summary[model]["avg_duration_ms"] / 1000
            bar = ax.bar(i - width / 2, all_calls, width, color=colors[model])
            ax.bar_label(bar, labels=[f"{all_calls:.1f} s"], padding=2, fontsize=9)
            warm = summary[model].get("avg_duration_ms_warm")
            if warm is not None:
                bar = ax.bar(i + width / 2, warm / 1000, width, color=colors[model], hatch="//", edgecolor="white")
                ax.bar_label(bar, labels=[f"{warm / 1000:.1f} s"], padding=2, fontsize=9)

        ax.set_xticks(range(len(models)), [self._short(m) for m in models])
        ax.set_ylabel("segundos")
        ax.set_title("Tiempo medio por llamada")
        ax.legend(handles=[
            Patch(facecolor="gray", label="todas las llamadas"),
            Patch(facecolor="gray", hatch="//", edgecolor="white", label="sin carga del modelo"),
        ])
        ax.margins(y=0.12)
        return self._save(fig, "duration.png")

    def plot_tokens(self, summary: dict[str, dict]) -> Path:
        """Mean tokens per call: input, output and total."""
        return self._plot_grouped(
            summary,
            groups=[("Entrada", "avg_tokens_input"), ("Salida", "avg_tokens_output"), ("Total", "avg_tokens_total")],
            title="Tokens medios por llamada",
            ylabel="tokens",
            value_format=lambda v: f"{v:,.0f}",
            missing_note="Entrada y salida: el log aún no las registra (llm.tokens_input / llm.tokens_output).",
            filename="tokens.png",
        )

    def plot_cost(self, summary: dict[str, dict]) -> Path:
        """Mean cost per call: input, output and total."""
        return self._plot_grouped(
            summary,
            groups=[("Entrada", "avg_cost_input_usd"), ("Salida", "avg_cost_output_usd"), ("Total", "avg_cost_total_usd")],
            title="Coste medio por llamada",
            ylabel="USD",
            value_format=lambda v: f"${v:.4f}",
            missing_note="Entrada y salida: el log aún no las registra (llm.cost_input_usd / llm.cost_output_usd).",
            filename="cost.png",
        )

    def plot_heatmap(self, matrix: dict[str, dict[str, tuple[int, int]]], title: str, filename: str) -> Path:
        """
        matrix[model][task] = (hits, total). Each cell shows the probability of a correct answer
        and the counts behind it, because a probability from 20 calls is not the same as from 2.
        """
        models = list(matrix)
        tasks = list(next(iter(matrix.values())))
        values = np.array([
            [(matrix[m][t][0] / matrix[m][t][1]) if matrix[m][t][1] else np.nan for t in tasks]
            for m in models
        ])

        fig, ax = plt.subplots(figsize=(2.0 + 1.9 * len(tasks), 1.8 + 1.0 * len(models)))
        image = ax.imshow(values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(tasks)), [t.removesuffix("_evaluation") for t in tasks])
        ax.set_yticks(range(len(models)), [self._short(m) for m in models])
        for i, model in enumerate(models):
            for j, task in enumerate(tasks):
                hits, total = matrix[model][task]
                value = values[i, j]
                text = "sin datos" if not total else f"{value:.2f}\n({hits}/{total})"
                dark_cell = not np.isnan(value) and (value > 0.8 or value < 0.2)
                ax.text(j, i, text, ha="center", va="center", fontsize=9, color="white" if dark_cell else "black")
        fig.colorbar(image, ax=ax, label="probabilidad de acierto")
        ax.set_title(title, fontsize=10)
        return self._save(fig, filename)

    def _plot_grouped(self, summary, groups, title, ylabel, value_format, missing_note, filename) -> Path:
        models = list(summary)
        colors = self._model_colors(models)
        width = 0.8 / len(models)
        fig, ax = plt.subplots(figsize=(9, 5))
        any_missing = False
        any_positive = False

        for g, (label, key) in enumerate(groups):
            values = {m: summary[m].get(key) for m in models}
            if all(v is None for v in values.values()):
                any_missing = True
                ax.text(g, 0.03, "sin datos", transform=ax.get_xaxis_transform(),
                        ha="center", color="gray", style="italic")
                continue
            for i, model in enumerate(models):
                value = values[model]
                if value is None:
                    continue
                any_positive = any_positive or value > 0
                bar = ax.bar(g + (i - (len(models) - 1) / 2) * width, value, width, color=colors[model])
                ax.bar_label(bar, labels=[value_format(value)], padding=2, fontsize=8)

        ax.set_xticks(range(len(groups)), [label for label, _ in groups])
        ax.set_xlim(-0.5, len(groups) - 0.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(handles=[Patch(color=colors[m], label=self._short(m)) for m in models])
        if not any_positive:
            ax.set_ylim(0, 1)
            ax.text(0.5, 0.5, "todos los valores son 0 (modelos locales)", transform=ax.transAxes,
                    ha="center", color="gray")
        else:
            ax.margins(y=0.12)
        if any_missing:
            fig.text(0.01, 0.01, missing_note, fontsize=8, color="gray")
        return self._save(fig, filename)

    @staticmethod
    def _model_colors(models: list[str]) -> dict[str, tuple]:
        """Sorted, so a model keeps its colour in every chart."""
        palette = plt.get_cmap("tab10")
        return {model: palette(i % 10) for i, model in enumerate(sorted(models))}

    @staticmethod
    def _short(model: str) -> str:
        return model.split("/")[-1]

    def _save(self, fig, filename: str) -> Path:
        path = self.output_dir / filename
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path