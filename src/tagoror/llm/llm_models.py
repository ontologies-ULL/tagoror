from typing import Any

from pydantic import BaseModel, ConfigDict, Field 

class ExecutionMetrics(BaseModel):
    """
    Represents the execution metrics for a validation task, including duration, cost, and tokens consumed.
    """
    duration_ms: int
    cost: float
    tokens_consumed: int

class LLMPayload(BaseModel):
    user_prompt: str
    system_prompt: str | None = None
    temperature: float = 0.0
    response_model: type[BaseModel]
    allow_web_search: bool = False
    cache_name: str | None = None
    ttl: int | None = None
    task_id: str | None = None
    evaluation_id: str | None = None
    individual_name: str | None = None

class LLMResponse(BaseModel):
    raw_content: str | None = None
    parsed: BaseModel | None = None
    metrics: ExecutionMetrics = Field(default_factory=ExecutionMetrics) 

class LLMProviderResult(BaseModel):
    """
    Unnormalized provider output returned to the shared client lifecycle.
    """
    raw_response: Any
    parsed: BaseModel
    content: str | None = None
    original_content: str | None = None
    reasoning_content: str | None = None

class ModelProfile(BaseModel):
    """
    Everything the system needs to know about ONE concrete model. Prices are USD per million tokens.
    """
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
