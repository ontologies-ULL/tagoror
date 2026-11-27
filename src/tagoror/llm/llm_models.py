from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from tagoror.core.audit_models import TaskStatus


class TaskValidationContent(BaseModel):
    status: TaskStatus = Field(
        ..., 
        description="State of the validation task, which can be success, failure, skipped, or partial success."
    )
    findings: list[str] = Field(
        default_factory=list,
        description="List of specific errors found during the validation task."
    )
    reasoning: str = Field(
        ...,
        description="Step-by-step explanation of the validation process, highlighting any potential hallucinations."
    )

    @field_validator("status", mode="before")
    @classmethod
    def normalize_status(cls, value: str) -> TaskStatus:
        """Normalize unstructured status inputs into strict TaskStatus enum values."""
        if isinstance(value, str):
            val = value.lower().strip()
            if val in ["success", "compliant", "passed", "pass", "ok", "true"]:
                return TaskStatus.SUCCESS
            if val in ["failure", "failed", "non-compliant", "non_compliant", "error", "false"]:
                return TaskStatus.FAILURE
        return TaskStatus.SKIPPED

class LLMPayload(BaseModel):
    user_prompt: str
    system_prompt: str | None = None
    temperature: float = 0.0
    response_model: type[BaseModel] = TaskValidationContent 
    allow_web_search: bool = False
    cache_name: str | None = None
    ttl: int | None = None
    task_id: str | None = None
    evaluation_id: str | None = None
    expected_status: TaskStatus | None = None

class LLMResponse(BaseModel):
    raw_content: str | None = None
    parsed: TaskValidationContent | None = None
    tokens_consumed: int
    duration_ms: int
    cost: float

class LLMProviderResult(BaseModel):
    """Unnormalized provider output returned to the shared client lifecycle."""

    raw_response: Any
    parsed: BaseModel
    content: str | None = None
    original_content: str | None = None
    reasoning_content: str | None = None


class ModelProfile(BaseModel):
    """Everything the system needs to know about ONE concrete model. Prices are USD per million tokens."""
    model_config = ConfigDict(frozen=True)
 
    provider: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    price_in_per_m: float = Field(ge=0)
    price_out_per_m: float = Field(ge=0)
    requests_per_minute: float | None = Field(default=None, gt=0)
    context_window: int | None = None
    deprecation_date: str | None = None
    pricing_source: str
 
    @property
    def key(self) -> str:
        return f"{self.provider}/{self.model_name}"
