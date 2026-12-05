from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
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
        """Show mean and median duration per call."""
        models = list(summary)
        colors = self._model_colors(models)
        width = 0.38
        fig, ax = plt.subplots(figsize=(8, 5))

        for i, model in enumerate(models):
            stats = summary[model]
            all_calls = stats["avg_duration_ms"]
            all_position = i - width / 2
            bar = ax.bar(
                all_position,
                all_calls / 1000,
                width,
                color=colors[model],
            )
            ax.bar_label(
                bar,
                labels=[f"mean {all_calls / 1000:.1f} s"],
                padding=2,
                fontsize=8,
            )
            self._mark_median(
                ax,
                all_position,
                stats.get("median_duration_ms"),
            )

            warm = summary[model].get("avg_duration_ms_warm")
            if warm is not None:
                warm_position = i + width / 2
                bar = ax.bar(
                    warm_position,
                    warm / 1000,
                    width,
                    color=colors[model],
                    hatch="//",
                    edgecolor="white",
                )
                ax.bar_label(
                    bar,
                    labels=[f"mean {warm / 1000:.1f} s"],
                    padding=2,
                    fontsize=8,
                )
                self._mark_median(
                    ax,
                    warm_position,
                    stats.get("median_duration_ms_warm"),
                )

        ax.set_xticks(range(len(models)), [self._short(m) for m in models])
        ax.set_ylabel("Seconds")
        ax.set_title("Call duration: mean and median")
        ax.legend(handles=[
            Patch(facecolor="gray", label="Mean: all calls"),
            Patch(
                facecolor="gray",
                hatch="//",
                edgecolor="white",
                label="Mean: without model loading",
            ),
            Line2D(
                [],
                [],
                color="black",
                marker="D",
                linestyle="none",
                label="Median",
            ),
        ])
        ax.margins(y=0.2)
        return self._save(fig, "duration.png")

    @staticmethod
    def _mark_median(ax, position: float, median_ms: float | None) -> None:
        if median_ms is None:
            return
        median_seconds = median_ms / 1000
        ax.scatter(position, median_seconds, color="black", marker="D", zorder=4)
        ax.annotate(
            f"med {median_seconds:.1f}",
            (position, median_seconds),
            xytext=(0, -13),
            textcoords="offset points",
            ha="center",
            fontsize=7,
        )

    def plot_tokens(self, summary: dict[str, dict]) -> Path:
        """Mean tokens per call: input, output and total."""
        return self._plot_grouped(
            summary,
            groups=[("Input", "avg_tokens_input"), ("Output", "avg_tokens_output"), ("Total", "avg_tokens_total")],
            title="Average tokens per call",
            ylabel="Tokens",
            value_format=lambda v: f"{v:,.0f}",
            missing_note="Input and output values are not available in the telemetry logs.",
            filename="tokens.png",
        )

    def plot_cost(self, summary: dict[str, dict]) -> Path:
        """Mean cost per call: input, output and total."""
        return self._plot_grouped(
            summary,
            groups=[("Input", "avg_cost_input_usd"), ("Output", "avg_cost_output_usd"), ("Total", "avg_cost_total_usd")],
            title="Average cost per call",
            ylabel="USD",
            value_format=lambda v: f"${v:.4f}",
            missing_note="Input and output costs are not available in the telemetry logs.",
            filename="cost.png",
        )

    def plot_heatmap(
        self,
        matrix: dict[str, dict[str, tuple[int | float, int]]],
        title: str,
        filename: str,
        colorbar_label: str = "Correct-answer probability",
    ) -> Path:
        """
        matrix[model][task] = (hits, total). Each cell shows the probability of a correct answer
        and the counts behind it, because a probability from 20 calls is not the same as from 2.
        """
        return self._plot_matrix(
            matrix,
            title,
            filename,
            x_labels=sorted(
                {
                    label
                    for model_data in matrix.values()
                    for label in model_data
                }
            ),
            colorbar_label=colorbar_label,
        )

    def plot_temperature_heatmap(
        self,
        matrix: dict[str, dict[str, tuple[int | float, int]]],
        title: str,
        filename: str,
        colorbar_label: str,
    ) -> Path:
        """Plot a model-by-temperature matrix with sample counts in each cell."""
        temperatures = {
            temperature
            for model_data in matrix.values()
            for temperature in model_data
        }
        x_labels = sorted(
            temperatures,
            key=lambda value: (
                value == "unknown",
                float(value) if value != "unknown" else 0,
            ),
        )
        return self._plot_matrix(
            matrix,
            title,
            filename,
            x_labels=x_labels,
            colorbar_label=colorbar_label,
        )

    def _plot_matrix(
        self,
        matrix: dict[str, dict[str, tuple[int | float, int]]],
        title: str,
        filename: str,
        x_labels: list[str],
        colorbar_label: str,
    ) -> Path:
        models = list(matrix)
        values = np.array([
            [
                (
                    matrix[model].get(label, (0, 0))[0]
                    / matrix[model].get(label, (0, 0))[1]
                )
                if matrix[model].get(label, (0, 0))[1]
                else np.nan
                for label in x_labels
            ]
            for model in models
        ])

        fig, ax = plt.subplots(
            figsize=(2.0 + 1.9 * len(x_labels), 1.8 + 1.0 * len(models))
        )
        image = ax.imshow(values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(x_labels)), x_labels)
        ax.set_xlabel("Hallucination evaluation")
        ax.set_yticks(range(len(models)), [self._short(m) for m in models])
        for i, model in enumerate(models):
            for j, label in enumerate(x_labels):
                numerator, total = matrix[model].get(label, (0, 0))
                value = values[i, j]
                if not total:
                    text = "No data"
                else:
                    text = f"{value:.2f}\n({numerator}/{total})"
                dark_cell = not np.isnan(value) and (value > 0.8 or value < 0.2)
                ax.text(j, i, text, ha="center", va="center", fontsize=9, color="white" if dark_cell else "black")
        fig.colorbar(image, ax=ax, label=colorbar_label)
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
        if not any_positive and not any_missing:
            ax.set_ylim(0, 1)
            ax.text(0.5, 0.5, "All values are 0 (local models)", transform=ax.transAxes,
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

    def _save(self, fig, filename: str, dir: str | None = None) -> Path:
        if dir is None:
            dir = ""
        path = self.output_dir / dir / filename
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path
