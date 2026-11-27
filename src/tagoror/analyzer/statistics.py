from collections import Counter, defaultdict
from collections.abc import Callable

import numpy as np

from tagoror.analyzer.analyzer_models import QueryRecord

ComparisonData = dict
Summary = dict[str, int | float | dict | None]


class EvaluationStatistics:
    """Calculates numeric summaries and heatmap inputs from query records."""

    def __init__(
        self,
        records: list[QueryRecord],
        comparisons: ComparisonData,
    ) -> None:
        self.records = records
        self.comparisons = comparisons

    @staticmethod
    def _numeric_stats(
        values: list[int | float | None],
    ) -> tuple[float | None, float | None, float | None]:
        array = np.asarray([value for value in values if value is not None], dtype=float)
        if not array.size:
            return None, None, None
        return (
            round(float(np.mean(array)), 6),
            round(float(np.median(array)), 6),
            round(float(np.std(array)), 6),
        )

    @staticmethod
    def _rate_summary(values: list[bool]) -> dict[str, int | float | None]:
        array = np.asarray(values, dtype=float)
        return {
            "hits": int(np.sum(array)),
            "total": int(array.size),
            "rate": round(float(np.mean(array)), 6) if array.size else None,
            "median": round(float(np.median(array)), 6) if array.size else None,
            "stddev": round(float(np.std(array)), 6) if array.size else None,
        }

    @staticmethod
    def _agreement_summary(
        values: list[float],
        counts: list[tuple[int, int]],
    ) -> dict[str, int | float | None]:
        array = np.asarray(values, dtype=float)
        matches = sum(agreeing for agreeing, _ in counts)
        comparisons = sum(total for _, total in counts)
        return {
            "total": int(array.size),
            "matches": matches,
            "comparisons": comparisons,
            "rate": (
                round(matches / comparisons, 6)
                if comparisons
                else None
            ),
            "median": round(float(np.median(array)), 6) if array.size else None,
            "stddev": round(float(np.std(array)), 6) if array.size else None,
        }

    @staticmethod
    def temperature_key(temperature: float | None) -> str:
        return "unknown" if temperature is None else str(temperature)

    def summarize_records(self, records: list[QueryRecord]) -> Summary:
        comparisons = self.comparisons
        duration = self._numeric_stats([record.duration_ms for record in records])
        input_tokens = self._numeric_stats(
            [record.tokens_input for record in records]
        )
        output_tokens = self._numeric_stats(
            [record.tokens_output for record in records]
        )
        total_tokens = self._numeric_stats(
            [record.tokens_total for record in records]
        )
        input_cost = self._numeric_stats([record.cost_input_usd for record in records])
        output_cost = self._numeric_stats(
            [record.cost_output_usd for record in records]
        )
        total_cost = self._numeric_stats([record.cost_usd for record in records])
        reasoning = self._numeric_stats(
            [len(record.reasoning) for record in records]
        )
        labelled = [
            record
            for record in records
            if record.expected_status is not None and record.status != "unparseable"
        ]
        accuracy = self._rate_summary(
            [record.status == record.expected_status for record in labelled]
        )
        error_rate = self._rate_summary(
            [record.status != record.expected_status for record in labelled]
        )
        agreement_records = [
            record
            for record in records
            if id(record) in comparisons["agreement_by_record"]
        ]
        agreements = self._agreement_summary(
            [
                comparisons["agreement_by_record"][id(record)]
                for record in agreement_records
            ],
            [
                comparisons["agreement_counts_by_record"][id(record)]
                for record in agreement_records
            ],
        )
        finding_scores = [
            comparisons["finding_similarity_by_record"][id(record)]
            for record in records
            if id(record) in comparisons["finding_similarity_by_record"]
        ]
        warm_duration = self._numeric_stats(
            [
                record.duration_ms
                for record in records
                if not record.cold_start
            ]
        )
        return {
            "calls": len(records),
            "cold_start_calls": sum(record.cold_start is True for record in records),
            "avg_duration_ms": self._rounded_mean(duration[0]),
            "median_duration_ms": duration[1],
            "stddev_duration_ms": duration[2],
            "avg_duration_ms_warm": self._rounded_mean(warm_duration[0]),
            "median_duration_ms_warm": warm_duration[1],
            "stddev_duration_ms_warm": warm_duration[2],
            "avg_tokens_input": input_tokens[0],
            "median_tokens_input": input_tokens[1],
            "stddev_tokens_input": input_tokens[2],
            "avg_tokens_output": output_tokens[0],
            "median_tokens_output": output_tokens[1],
            "stddev_tokens_output": output_tokens[2],
            "avg_tokens_total": self._rounded_mean(total_tokens[0]),
            "median_tokens_total": total_tokens[1],
            "stddev_tokens_total": total_tokens[2],
            "avg_cost_input_usd": input_cost[0],
            "median_cost_input_usd": input_cost[1],
            "stddev_cost_input_usd": input_cost[2],
            "avg_cost_output_usd": output_cost[0],
            "median_cost_output_usd": output_cost[1],
            "stddev_cost_output_usd": output_cost[2],
            "avg_cost_total_usd": total_cost[0],
            "median_cost_total_usd": total_cost[1],
            "stddev_cost_total_usd": total_cost[2],
            "avg_reasoning_chars": self._rounded_mean(reasoning[0]),
            "median_reasoning_chars": reasoning[1],
            "stddev_reasoning_chars": reasoning[2],
            "expected_accuracy": accuracy if labelled else None,
            "expected_error_rate": error_rate if labelled else None,
            "branch_agreement": agreements if agreements["total"] else None,
            "mean_findings_jaccard": (
                round(float(np.mean(np.asarray(finding_scores, dtype=float))), 6)
                if finding_scores
                else None
            ),
            "answers": dict(Counter(record.status for record in records)),
        }

    @staticmethod
    def _rounded_mean(value: float | None) -> int | None:
        return round(value) if value is not None else None

    def summarize_by(
        self,
        key: Callable[[QueryRecord], str],
    ) -> dict[str, Summary]:
        groups: dict[str, list[QueryRecord]] = defaultdict(list)
        for record in self.records:
            groups[key(record)].append(record)
        return {
            group: self.summarize_records(records)
            for group, records in sorted(groups.items())
        }

    def by_model(self) -> dict[str, Summary]:
        return self.summarize_by(lambda record: record.model)

    def by_temperature(self) -> dict[str, Summary]:
        return self.summarize_by(
            lambda record: self.temperature_key(record.temperature)
        )

    def by_model_temperature(self) -> dict[str, dict[str, Summary]]:
        groups: dict[tuple[str, str], list[QueryRecord]] = defaultdict(list)
        for record in self.records:
            groups[
                (record.model, self.temperature_key(record.temperature))
            ].append(record)
        result: dict[str, dict[str, Summary]] = defaultdict(dict)
        for (model, temperature), records in sorted(groups.items()):
            result[model][temperature] = self.summarize_records(records)
        return dict(result)

    @staticmethod
    def difference_ranges(summaries: dict[str, Summary]) -> dict[str, float | None]:
        differences = {}
        for metric in ("avg_duration_ms", "avg_tokens_total", "avg_cost_total_usd"):
            values = np.asarray(
                [
                    group[metric]
                    for group in summaries.values()
                    if group[metric] is not None
                ],
                dtype=float,
            )
            differences[metric] = (
                round(float(np.ptp(values)), 6) if values.size > 1 else None
            )
        for metric, result_key in (
            ("expected_accuracy", "expected_accuracy_rate"),
            ("expected_error_rate", "expected_error_rate"),
            ("branch_agreement", "branch_agreement_rate"),
        ):
            values = np.asarray(
                [
                    group[metric]["rate"]
                    for group in summaries.values()
                    if group[metric] is not None
                ],
                dtype=float,
            )
            differences[result_key] = (
                round(float(np.ptp(values)), 6) if values.size > 1 else None
            )
        return differences

    def _result_value(self, record: QueryRecord, metric: str) -> bool | float | None:
        if record.status == "unparseable":
            return None
        elif metric in {"accuracy"}:
            if record.expected_status is None:
                return None
            is_correct = record.status == record.expected_status
            return is_correct
        elif metric in {"agreement"}:
            return self.comparisons["agreement_by_record"].get(id(record))
        return None

    def heatmap_by_task_temperature(
        self,
        metric: str,
    ) -> dict[str, dict[str, dict[str, tuple[int, int]]]]:
        groups: dict[tuple[str, str, str], list[QueryRecord]] = defaultdict(list)
        task_cells: set[tuple[str, str, str]] = set()
        for record in self.records:
            cell = (
                record.task_id or "unclassified",
                record.model,
                self.temperature_key(record.temperature),
            )
            task_cells.add(cell)
            value = self._result_value(record, metric)
            if value is not None:
                groups[cell].append(record)

        matrix: dict[str, dict[str, dict[str, tuple[int, int]]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        for task, model, temperature in sorted(task_cells):
            matrix[task][model][temperature] = self._heatmap_cell(
                metric,
                groups[(task, model, temperature)],
            )
        return {task: dict(models) for task, models in matrix.items()}

    def heatmap_by_model_temperature(
        self,
        metric: str,
    ) -> dict[str, dict[str, tuple[int, int]]]:
        groups: dict[tuple[str, str], list[QueryRecord]] = defaultdict(list)
        cells: set[tuple[str, str]] = set()
        
        for record in self.records:
            cell = (record.model, self.temperature_key(record.temperature))
            cells.add(cell)
            value = self._result_value(record, metric)
            if value is not None:
                groups[cell].append(record)
        
        matrix: dict[str, dict[str, tuple[int, int]]] = defaultdict(dict)
        for model, temperature in sorted(cells):
            matrix[model][temperature] = self._heatmap_cell(
                metric,
                groups[(model, temperature)],
            )
        return dict(matrix)

    def heatmap_by_task(
        self,
        metric: str,
    ) -> dict[str, dict[str, tuple[int, int]]]:
        groups: dict[tuple[str, str], list[QueryRecord]] = defaultdict(list)
        task_cells: set[tuple[str, str]] = set()
        for record in self.records:
            cell = (record.model, record.task_id or "unclassified")
            task_cells.add(cell)
            value = self._result_value(record, metric)
            if value is not None:
                groups[cell].append(record)
        matrix: dict[str, dict[str, tuple[int, int]]] = defaultdict(dict)
        for model, task in sorted(task_cells):
            matrix[model][task] = self._heatmap_cell(metric, groups[(model, task)])
        return dict(matrix)

    def _heatmap_cell(
        self,
        metric: str,
        records: list[QueryRecord],
    ) -> tuple[int, int]:
        if metric == "agreement":
            comparisons = [
                self.comparisons["agreement_counts_by_record"][id(record)]
                for record in records
                if id(record) in self.comparisons["agreement_counts_by_record"]
            ]
            return (
                sum(agreeing for agreeing, _ in comparisons),
                sum(compared for _, compared in comparisons),
            )
        values = [self._result_value(record, metric) for record in records]
        valid_values = [value for value in values if value is not None]
        return int(np.sum(np.asarray(valid_values, dtype=float))), len(valid_values)
