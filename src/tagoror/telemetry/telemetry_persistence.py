from datetime import datetime
from pathlib import Path
from textwrap import indent

from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor


def format_readable_span(span: ReadableSpan) -> str:
    duration_ms = ((span.end_time or 0) - (span.start_time or 0)) / 1e6
    is_error = span.status.status_code.name == "ERROR"
    status_icon = "🛑" if is_error else "✅"
    attributes = span.attributes or {}
    model_name = attributes.get("llm.model")
    temperature = attributes.get("llm.temperature")
    individual_name = (
        attributes.get("llm.individual_name")
        or attributes.get("individual_name")
        or attributes.get("entity.individual_id")
    )
    output = (
        f"[{span.status.status_code.name}] {status_icon} Span: '{span.name}' "
        f"| Duration: {duration_ms:.2f}ms"
    )
    if individual_name:
        output += f" | Individual: {individual_name}"
    if model_name:
        output += f" | Model: {model_name}"
    if temperature is not None:
        output += f" | Temperature: {temperature}"
    output += "\n"

    raw_response = attributes.get("llm.response.raw")
    reasoning_response = attributes.get("llm.reasoning.raw")
    if is_error:
        if span.status.description:
            output += f"    👉 Description: {span.status.description}\n"
        for event in span.events or ():
            event_attributes = event.attributes or {}
            if "exception.type" in event_attributes:
                exception_type = event_attributes.get(
                    "exception.type", "UnknownException"
                )
                exception_message = event_attributes.get(
                    "exception.message", "No message provided"
                )
                stacktrace = event_attributes.get("exception.stacktrace", "")
                output += (
                    f"    🔥 Exception ({exception_type}): "
                    f"{exception_message}\n"
                )
                if stacktrace:
                    output += f"    📜 StackTrace:\n{stacktrace}\n"
    if raw_response is not None:
        output += "    🤖 Original AI output (before validation):\n"
        output += f"{indent(str(raw_response), '        ')}\n"
    if reasoning_response is not None:
        output += "    🧠 Chain-of-thought reasoning:\n"
        output += f"{indent(str(reasoning_response), '        ')}\n"
    return output


def configure_telemetry_persistence(logs_dir: Path) -> Path:
    readable_dir = logs_dir / "readable"
    detailed_dir = logs_dir / "detailed"
    readable_dir.mkdir(parents=True, exist_ok=True)
    detailed_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    provider = TracerProvider()

    detailed_path = detailed_dir / f"telemetry_detailed_{timestamp}.json"
    detailed_file = detailed_path.open("w", encoding="utf-8")
    provider.add_span_processor(
        SimpleSpanProcessor(ConsoleSpanExporter(out=detailed_file))
    )

    readable_file = (readable_dir / f"telemetry_readable_{timestamp}.log").open(
        "w", encoding="utf-8"
    )
    provider.add_span_processor(
        SimpleSpanProcessor(
            ConsoleSpanExporter(out=readable_file, formatter=format_readable_span)
        )
    )
    trace.set_tracer_provider(provider)
    return detailed_path
