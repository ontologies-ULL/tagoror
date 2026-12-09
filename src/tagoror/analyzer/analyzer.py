import re
from pathlib import Path

from tagoror.analyzer.comparison_analyzer import ComparisonAnalyzer
from tagoror.analyzer.plotter import ResultPlotter
from tagoror.analyzer.report_writer import ReportWriter
from tagoror.analyzer.statistics import EvaluationStatistics
from tagoror.telemetry.telemetry_reader import TelemetryReader


class Analyzer:
    """Facade coordinating telemetry loading, analysis, reporting, and plots."""

    def __init__(
        self,
        logs_path: Path | None = None,
        target_file: Path = Path("analysis_results.json"),
    ) -> None:
        if logs_path is None:
            logs_path = target_file.parent / "logs" 
        self.logs_path = logs_path
        self.target_file = target_file
        self.records = TelemetryReader.read(logs_path)
        self.comparisons = ComparisonAnalyzer(self.records).analyze()
        self.statistics = EvaluationStatistics(self.records, self.comparisons)

    def summarize_by_model(self) -> dict:
        return self.statistics.by_model()

    def summarize_by_temperature(self) -> dict:
        return self.statistics.by_temperature()

    def summarize_by_model_temperature(self) -> dict:
        return self.statistics.by_model_temperature()

    def generate_report(self) -> Path:
        """Write the text and JSON reports, then render the applicable charts."""
        self.target_file.parent.mkdir(parents=True, exist_ok=True)
        report_path = self.target_file.with_suffix(".txt")
        report_path.write_text(
            "\n".join(
                ReportWriter.report_lines(
                    self.logs_path,
                    self.records,
                    self.comparisons,
                    self.statistics,
                )
            ),
            encoding="utf-8",
        )
        self.save_results()
        self._generate_charts()
        return report_path

    def save_results(self) -> None:
        ReportWriter.save_json(
            self.target_file,
            self.records,
            self.comparisons,
            self.statistics,
        )

    def _generate_charts(self) -> None:
        by_model = self.statistics.by_model()
        if not by_model:
            return

        plotter = ResultPlotter(self.target_file.parent)
        plotter.plot_duration(by_model)
        plotter.plot_tokens(by_model)
        plotter.plot_cost(by_model)

        temperatures = {
            self.statistics.temperature_key(record.temperature)
            for record in self.records
        }
        if len(temperatures) > 1:
            self._plot_temperature_maps(plotter)
        else:
            self._plot_all_task_maps(plotter)

    def _plot_temperature_maps(self, plotter: ResultPlotter) -> None:
        overall_maps = (
            ("accuracy", "Expected accuracy", "Accuracy"),
            ("agreement", "Branch agreement", "Agreement probability"),
            ("error", "Expected error rate", "Error rate"),
        )
        for metric, label, colorbar_label in overall_maps:
            overall_matrix = self.statistics.heatmap_by_model_temperature(metric)
            if any(
                total
                for row in overall_matrix.values()
                for _, total in row.values()
            ):
                plotter.plot_temperature_heatmap(
                    overall_matrix,
                    title=f"{label} by model and temperature",
                    filename=f"temperature_{metric}.png",
                    colorbar_label=colorbar_label,
                )

        per_task_maps = (
            ("accuracy", "Accuracy", "Accuracy"),
            ("agreement", "Agreement", "Agreement probability"),
            ("error", "Error rate", "Error rate"),
        )
        for metric, label, colorbar_label in per_task_maps:
            for task, matrix in self.statistics.heatmap_by_task_temperature(
                metric
            ).items():
                filename = self._task_filename(task, metric)
                plotter.plot_temperature_heatmap(
                    matrix,
                    title=f"{task}: {label} by temperature",
                    filename=filename,
                    colorbar_label=colorbar_label,
                )

    def _plot_all_task_maps(self, plotter: ResultPlotter) -> None:
        for metric, label in (
            ("accuracy", "Expected accuracy"),
            ("agreement", "Branch agreement"),
            ("error", "Expected error rate"),
        ):
            matrix = self.statistics.heatmap_by_task(metric)
            if matrix:
                plotter.plot_heatmap(
                    matrix,
                    title=f"All hallucination evaluations: {label}",
                    filename=f"hallucinations_{metric}.png",
                    colorbar_label=(
                        "Accuracy"
                        if metric == "accuracy"
                        else "Agreement probability"
                        if metric == "agreement"
                        else "Error rate"
                    ),
                )

    @staticmethod
    def _task_filename(task: str, metric: str) -> str:
        safe_task = re.sub(r"[^a-zA-Z0-9_-]+", "_", task).strip("_")
        return f"{safe_task}_{metric}_by_temperature.png"
