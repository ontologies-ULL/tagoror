from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from tagoror.analyzer.analyzer_models import QueryRecord


class ComparisonAnalyzer:
    """Compares predictions and findings belonging to the same evaluation case."""

    def __init__(self, records: list[QueryRecord]) -> None:
        self.records = records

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
    def _normalize_finding(finding: str) -> str:
        return " ".join(finding.casefold().split())

    def analyze(self) -> dict:
        cases: dict[tuple[str, str], list[QueryRecord]] = defaultdict(list)
        for record in self.records:
            if record.evaluation_id is not None:
                cases[(record.source_file, record.evaluation_id)].append(record)

        agreement_by_record: dict[int, float] = {}
        agreement_counts_by_record: dict[int, tuple[int, int]] = {}
        similarity_by_record: dict[int, list[float]] = defaultdict(list)
        case_summaries = []
        all_jaccards: list[float] = []
        exact_pairs = 0
        pair_count = 0

        for (source_file, evaluation_id), case_records in sorted(cases.items()):
            valid_records = [
                record for record in case_records if record.status != "unparseable"
            ]
            for record in valid_records:
                peers = [other for other in valid_records if other is not record]
                if peers:
                    agreeing_peers = sum(
                        peer.status == record.status for peer in peers
                    )
                    agreement_counts_by_record[id(record)] = (
                        agreeing_peers,
                        len(peers),
                    )
                    agreement_by_record[id(record)] = agreeing_peers / len(peers)

            finding_sets = {
                id(record): {
                    self._normalize_finding(finding) for finding in record.findings
                }
                for record in case_records
            }
            case_jaccards = []
            case_exact_pairs = 0
            for left, right in combinations(case_records, 2):
                left_set, right_set = finding_sets[id(left)], finding_sets[id(right)]
                union = left_set | right_set
                jaccard = len(left_set & right_set) / len(union) if union else 1.0
                case_jaccards.append(jaccard)
                all_jaccards.append(jaccard)
                pair_count += 1
                if left_set == right_set:
                    case_exact_pairs += 1
                    exact_pairs += 1
                similarity_by_record[id(left)].append(jaccard)
                similarity_by_record[id(right)].append(jaccard)

            status_counts = Counter(record.status for record in valid_records)
            leaders = [
                status
                for status, count in status_counts.items()
                if count == max(status_counts.values(), default=0)
            ]
            agreement_scores = [
                agreement_by_record[id(record)]
                for record in valid_records
                if id(record) in agreement_by_record
            ]
            agreement_counts = [
                agreement_counts_by_record[id(record)]
                for record in valid_records
                if id(record) in agreement_counts_by_record
            ]
            finding_intersection = (
                set.intersection(*finding_sets.values()) if finding_sets else set()
            )
            case_summaries.append(
                {
                    "source_file": source_file,
                    "evaluation_id": evaluation_id,
                    "task_id": case_records[0].task_id,
                    "prediction_count": len(case_records),
                    "status_counts": dict(status_counts),
                    "majority_status": leaders[0] if len(leaders) == 1 else None,
                    "agreement_with_other_branches": self._agreement_summary(
                        agreement_scores,
                        agreement_counts,
                    ),
                    "findings": {
                        "pair_count": len(case_jaccards),
                        "exact_match_pairs": case_exact_pairs,
                        "mean_jaccard": (
                            round(float(np.mean(case_jaccards)), 6)
                            if case_jaccards
                            else None
                        ),
                        "common_findings": sorted(finding_intersection),
                    },
                }
            )

        return {
            "agreement_by_record": agreement_by_record,
            "agreement_counts_by_record": agreement_counts_by_record,
            "finding_similarity_by_record": {
                record_id: round(float(np.mean(scores)), 6)
                for record_id, scores in similarity_by_record.items()
            },
            "cases": case_summaries,
            "findings": {
                "pair_count": pair_count,
                "exact_match_pairs": exact_pairs,
                "mean_jaccard": (
                    round(float(np.mean(all_jaccards)), 6) if all_jaccards else None
                ),
            },
        }
