from pydantic import BaseModel, Field


class QueryRecord(BaseModel):
    """One call to the LLM, as recorded in a telemetry log."""

    source_file: str
    task_id: str | None = None
    evaluation_id: str | None = None
    model: str
    temperature: float | None = None
    expected_status: str | None = None
    duration_ms: int = 0
    cold_start: bool | None = None
    tokens_total: int = 0
    tokens_input: int | None = None
    tokens_output: int | None = None
    cost_usd: float | None = None
    cost_input_usd: float | None = None
    cost_output_usd: float | None = None
    status: str = "unparseable"
    reasoning: str = ""
    findings: list[str] = Field(default_factory=list)