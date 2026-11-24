from pydantic import BaseModel


class QueryRecord(BaseModel):
    """One call to the LLM, as recorded in a telemetry log."""

    source_file: str
    model: str
    temperature: float | None = None
    duration_ms: int
    tokens_total: int 
    tokens_input: int | None = None
    tokens_output: int | None = None
    cold_start: bool | None = None
    status: str
    reasoning: str = ""
    findings: list[str] = []