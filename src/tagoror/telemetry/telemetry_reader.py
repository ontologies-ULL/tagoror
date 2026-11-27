import json
import re
from collections.abc import Iterator
from pathlib import Path

from tagoror.analyzer.analyzer_models import QueryRecord


class TelemetryReader:
    """Loads LLM query records from OpenTelemetry JSON span logs."""

    _WHITESPACE = re.compile(r"\s*")

    @classmethod
    def read(cls, logs_path: Path) -> list[QueryRecord]:
        if logs_path.is_dir():
            files = sorted(logs_path.glob("*.json"))
        elif logs_path.is_file():
            files = [logs_path]
        else:
            files = []

        return [
            cls._to_record(span, file.name)
            for file in files
            for span in cls._read_spans(file)
            if "llm.model" in span.get("attributes", {})
        ]

    @classmethod
    def _read_spans(cls, file: Path) -> Iterator[dict]:
        """Read concatenated JSON span objects from a telemetry file."""
        text = file.read_text(encoding="utf-8")
        decoder = json.JSONDecoder()
        position = cls._WHITESPACE.match(text, 0).end()
        while position < len(text):
            span, position = decoder.raw_decode(text, position)
            yield span
            position = cls._WHITESPACE.match(text, position).end()

    @classmethod
    def _to_record(cls, span: dict, source_file: str) -> QueryRecord:
        attrs = span["attributes"]
        answer = cls._parse_answer(attrs.get("llm.response.raw", ""))
        findings = answer.get("findings", [])
        if not isinstance(findings, list):
            findings = [findings]
        expected_status = attrs.get("llm.expected_status")
        return QueryRecord(
            source_file=source_file,
            task_id=attrs.get("llm.task_id"),
            evaluation_id=attrs.get("llm.evaluation_id"),
            model=attrs["llm.model"],
            temperature=attrs.get("llm.temperature"),
            expected_status=(
                str(expected_status).strip().lower()
                if expected_status is not None
                else None
            ),
            duration_ms=int(attrs.get("llm.duration_ms", 0) or 0),
            tokens_total=int(attrs.get("llm.tokens_consumed", 0) or 0),
            tokens_input=attrs.get("llm.tokens_in", attrs.get("llm.tokens_input")),
            tokens_output=attrs.get("llm.tokens_out", attrs.get("llm.tokens_output")),
            cost_usd=attrs.get("llm.cost_usd"),
            cost_input_usd=attrs.get(
                "llm.cost_per_m_in_usd",
                attrs.get("llm.cost_input_usd"),
            ),
            cost_output_usd=attrs.get(
                "llm.cost_per_m_out_usd",
                attrs.get("llm.cost_output_usd"),
            ),
            cold_start=cls._was_cold_start(span),
            status=str(answer.get("status", "unparseable")).strip().lower(),
            reasoning=str(answer.get("reasoning", "")).strip(),
            findings=[str(item) for item in findings],
        )

    @staticmethod
    def _was_cold_start(span: dict) -> bool | None:
        for event in span.get("events", []):
            attributes = event.get("attributes", {})
            if (
                event.get("name") == "lm_studio.model_load_state"
                and attributes.get("phase") == "before"
            ):
                return not attributes.get("loaded", True)
        return None

    @staticmethod
    def _parse_answer(raw: str) -> dict:
        try:
            answer = json.loads(raw)
        except ValueError:
            return {}
        return answer if isinstance(answer, dict) else {}
