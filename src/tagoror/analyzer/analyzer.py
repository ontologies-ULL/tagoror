import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Iterator

from query_record import QueryRecord



class Analyzer:
    _WHITESPACE = re.compile(r"\s*")
    """Reads telemetry logs (one file or a whole folder) and summarizes what each model did."""

    def __init__(self, logs_path: Path, target_file: Path = Path("analysis_results.json")) -> None:
        self.logs_path = logs_path
        self.target_file = target_file
        self.records: list[QueryRecord] = self.load_data()

    def load_data(self) -> list[QueryRecord]:
        files = sorted(self.logs_path.glob("*.json")) if self.logs_path.is_dir() else [self.logs_path]
        records = []
        for file in files:
            for span in self._read_spans(file):
                if "llm.model" in span.get("attributes", {}):
                    records.append(self._to_record(span, file.name))
        return records

    @staticmethod
    def _read_spans(file: Path) -> Iterator[dict]:
        """
        A log is NOT one JSON document: it is many JSON objects written one after
        another (one per span), so json.load() fails with "Extra data".
        raw_decode() reads ONE object and tells us where it ended.
        """
        text = file.read_text(encoding="utf-8")
        decoder = json.JSONDecoder()
        position = self._WHITESPACE.match(text, 0).end()
        while position < len(text):
            span, position = decoder.raw_decode(text, position)
            yield span
            position = self._WHITESPACE.match(text, position).end()

    @staticmethod
    def _to_record(span: dict, source_file: str) -> QueryRecord:
        attrs = span["attributes"]
        answer = Analyzer._parse_answer(attrs.get("llm.response.raw", ""))
        findings = answer.get("findings", [])
        if not isinstance(findings, list):
            findings = [findings]
        return QueryRecord(
            source_file=source_file,
            model=attrs["llm.model"],
            temperature=attrs.get("llm.temperature"),
            duration_ms=attrs["llm.duration_ms"],
            tokens_total=attrs["llm.tokens_consumed"],
            tokens_input=attrs.get("llm.tokens_input"),
            tokens_output=attrs.get("llm.tokens_output"),
            total_cost_usd=attrs.get("llm.cost_usd"),
            total_cost_per_m_in_usd=attrs.get("llm.cost_per_m_in_usd"),
            total_cost_per_m_out_usd=attrs.get("llm.cost_per_m_out_usd"),
            cold_start=Analyzer._was_cold_start(span),
            status=str(answer.get("status", "unparseable")).strip().lower(),
            reasoning=str(answer.get("reasoning", "")).strip(),
            findings=[str(item) for item in findings],
        )

    @staticmethod
    def _was_cold_start(span: dict) -> bool | None:
        """
          The local client records the model's load state before the call; None = no such event (remote model).
        """
        for event in span.get("events", []):
            if event.get("name") == "lm_studio.model_load_state" and event["attributes"].get("phase") == "before":
                return not event["attributes"].get("loaded", True)
        return None

    @staticmethod
    def _parse_answer(raw: str) -> dict:
        """'llm.response.raw' is a TEXT that itself contains a JSON, so it needs a second json.loads()."""
        try:
            answer = json.loads(raw)
        except ValueError:
            return {}
        return answer if isinstance(answer, dict) else {}

    def summarize_by_model(self) -> dict[str, dict]:
        groups: dict[str, list[QueryRecord]] = defaultdict(list)
        for record in self.records:
            groups[record.model].append(record)
        return {
            model: {
                "calls": len(records),
                "cold_start_calls": sum(1 for r in records if r.cold_start),
                "avg_duration_ms": round(mean(r.duration_ms for r in records)),
                "avg_duration_ms_warm": self._avg_warm_duration(records),
                "avg_tokens_total": round(mean(r.tokens_total for r in records)),
                "avg_reasoning_chars": round(mean(len(r.reasoning) for r in records)),
                "answers": dict(Counter(r.status for r in records)),
            }
            for model, records in groups.items()
        }

    @staticmethod
    def _avg_warm_duration(records: list[QueryRecord]) -> int | None:
        """Average duration of the calls that did NOT have to load the model."""
        warm = [r.duration_ms for r in records if not r.cold_start]
        return round(mean(warm)) if warm else None

    def generate_report(self) -> None:
        print(f"{len(self.records)} LLM calls read from {self.logs_path}\n")
        for model, stats in self.summarize_by_model().items():
            print(f"{model}")
            for key, value in stats.items():
                print(f"   {key:<22} {value}")

    def save_results(self) -> None:
        document = {
            "summary": self.summarize_by_model(),
            "records": [record.model_dump() for record in self.records],
        }
        self.target_file.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")