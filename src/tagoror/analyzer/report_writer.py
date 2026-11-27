import json
from pathlib import Path

from tagoror.analyzer.analyzer_models import QueryRecord
from tagoror.analyzer.statistics import EvaluationStatistics


class ReportWriter:
    """Formats analysis results as a readable report and a JSON document."""

    @staticmethod
    def report_lines(
        logs_path: Path,
        records: list[QueryRecord],
        comparisons: dict,
        statistics: EvaluationStatistics,
    ) -> list[str]:
        by_model = statistics.by_model()
        by_temperature = statistics.by_temperature()
        by_model_temperature = statistics.by_model_temperature()
        lines = [
            "LLM analysis report",
            f"Calls analyzed: {len(records)}",
            f"Telemetry source: {logs_path}",
            "",
            "Standard deviation (population SD), by model",
        ]
        if not by_model:
            lines.append("No LLM call records were found.")
        for model, summary in by_model.items():
            lines.append(
                f"  {model}: duration={summary['stddev_duration_ms']} ms, "
                f"tokens={summary['stddev_tokens_total']}, "
                f"cost={summary['stddev_cost_total_usd']} USD, "
                f"reasoning={summary['stddev_reasoning_chars']} chars"
            )

        lines.extend(["", "Mean and median by model"])
        for model, summary in by_model.items():
            lines.append(
                f"  {model}: duration={summary['avg_duration_ms']}/"
                f"{summary['median_duration_ms']} ms; "
                f"tokens={summary['avg_tokens_total']}/"
                f"{summary['median_tokens_total']}; "
                f"cost={summary['avg_cost_total_usd']}/"
                f"{summary['median_cost_total_usd']} USD; "
                f"outcomes={summary['answers']}"
            )

        lines.extend(["", "Mean and median by temperature"])
        for temperature, summary in by_temperature.items():
            lines.append(
                f"  {temperature}: duration={summary['avg_duration_ms']}/"
                f"{summary['median_duration_ms']} ms; "
                f"tokens={summary['avg_tokens_total']}/"
                f"{summary['median_tokens_total']}; "
                f"cost={summary['avg_cost_total_usd']}/"
                f"{summary['median_cost_total_usd']} USD"
            )

        lines.extend(
            [
                "",
                "Model and temperature comparison",
                "  Expected accuracy uses only calls with an expected status.",
                (
                    "  Branch agreement is the mean fraction of other branches "
                    "with the same status; it is not accuracy."
                ),
            ]
        )
        for model, temperatures in by_model_temperature.items():
            for temperature, summary in temperatures.items():
                accuracy = summary["expected_accuracy"]
                agreement = summary["branch_agreement"]
                lines.append(
                    f"  {model} @ {temperature}: "
                    f"accuracy={ReportWriter._rate_text(accuracy)}; "
                    f"agreement={ReportWriter._rate_text(agreement)}; "
                    f"mean/median duration="
                    f"{summary['avg_duration_ms']}/"
                    f"{summary['median_duration_ms']} ms; "
                    f"findings Jaccard={summary['mean_findings_jaccard']}"
                )

        lines.extend(["", "Difference ranges between group averages"])
        for title, summaries in (
            ("models", by_model),
            ("temperatures", by_temperature),
        ):
            differences = statistics.difference_ranges(summaries)
            lines.append(
                f"  {title}: duration={differences['avg_duration_ms']} ms; "
                f"tokens={differences['avg_tokens_total']}; "
                f"cost={differences['avg_cost_total_usd']} USD; "
                f"accuracy-rate range={differences['expected_accuracy_rate']}; "
                f"error-rate range={differences['expected_error_rate']}; "
                f"agreement-rate range={differences['branch_agreement_rate']}"
            )

        lines.extend(
            [
                "",
                "Findings coincidence (Jaccard over normalized exact text)",
                (
                    f"  Pairwise mean: {comparisons['findings']['mean_jaccard']}; "
                    f"identical sets: "
                    f"{comparisons['findings']['exact_match_pairs']}/"
                    f"{comparisons['findings']['pair_count']} pairs"
                ),
            ]
        )
        if not comparisons["cases"]:
            lines.append(
                "  Per-case comparison unavailable: telemetry has no "
                "evaluation_id metadata."
            )
        for case in comparisons["cases"]:
            findings = case["findings"]
            lines.append(
                f"  {case['evaluation_id']} ({case['source_file']}): "
                f"task={case['task_id']}; branches={case['prediction_count']}; "
                f"majority status={case['majority_status']}; "
                f"findings Jaccard={findings['mean_jaccard']}; "
                f"identical findings={findings['exact_match_pairs']}/"
                f"{findings['pair_count']}; "
                f"common findings={findings['common_findings']}"
            )
        return lines

    @staticmethod
    def _rate_text(value: dict | None) -> str:
        if value is None:
            return "not available"
        if "hits" not in value:
            return (
                f"{value['matches']}/{value['comparisons']} "
                f"({value['rate']:.1%}; "
                f"median={value['median']:.1%}, SD={value['stddev']:.3f})"
            )
        return (
            f"{value['hits']}/{value['total']} ({value['rate']:.1%}; "
            f"median={value['median']:.1%}, SD={value['stddev']:.3f})"
        )

    @staticmethod
    def save_json(
        target_file: Path,
        records: list[QueryRecord],
        comparisons: dict,
        statistics: EvaluationStatistics,
    ) -> None:
        by_model = statistics.by_model()
        by_temperature = statistics.by_temperature()
        document = {
            "summary": by_model,
            "by_temperature": by_temperature,
            "by_model_temperature": statistics.by_model_temperature(),
            "difference_ranges": {
                "by_model": statistics.difference_ranges(by_model),
                "by_temperature": statistics.difference_ranges(by_temperature),
            },
            "comparisons": {
                "findings": comparisons["findings"],
                "cases": comparisons["cases"],
            },
            "records": [record.model_dump() for record in records],
        }
        target_file.parent.mkdir(parents=True, exist_ok=True)
        target_file.write_text(
            json.dumps(document, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
