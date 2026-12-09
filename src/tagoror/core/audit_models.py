"""
Defines data models for validation results, execution metrics, and validation reports. These models are used to structure the data returned by the validation process, including individual task results, overall metrics, and system summaries. The models also include methods for assessing the success of the validation process based on individual task outcomes.
"""

from enum import Enum
from pydantic import BaseModel, ConfigDict, Field, field_validator
from tagoror.llm.llm_models import ExecutionMetrics, LLMResponse

class TaskStatus(Enum):
    """
    Indicates the status of a validation task, which can be success, failure, skipped, or partial success.
    """
    SUCCESS = "success"
    FAILURE = "failure"
    SKIPPED = "skipped"
    PARTIAL_SUCCESS = "partial_success"
    ERROR = "system_error" 
    
    @classmethod
    def _missing_(cls, value: object):
        if not isinstance(value, str):
            return None

        synonyms = {
            "compliant": cls.SUCCESS,
            "passed": cls.SUCCESS,
            "pass": cls.SUCCESS,
            "ok": cls.SUCCESS,
            "true": cls.SUCCESS,

            "failed": cls.FAILURE,
            "non-compliant": cls.FAILURE,
            "non_compliant": cls.FAILURE,
            "false": cls.FAILURE,
            "error": cls.FAILURE,

            "maybe": cls.PARTIAL_SUCCESS,
            "almost": cls.PARTIAL_SUCCESS,
        }
        return synonyms.get(value.lower().strip())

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
        val = value
        if isinstance(value, str):
            val = value.lower().strip()
        try:
            return TaskStatus(value)
        except ValueError:
            return TaskStatus.SKIPPED

class TaskOutcome(BaseModel):
    """
    Represents the outcome of a single validation task, including its ID, status, and findings.
    Metrics and rawResponse are optional for error cases.
    """
    task_id: str
    status: TaskStatus
    findings: list[str]
    temperature: float | None = None
    metrics: ExecutionMetrics | None = None
    parsed: LLMResponse | None = None 
    rawResponse: str | None = None

    model_config = ConfigDict(frozen=True)

class ExecutionSummary(BaseModel):
    """
    Represents the overall summary of a validation execution, including the individual ID, 
    timestamp, results of all tasks, total metrics, and a system summary.
    """
    individual_id: str
    timestamp: str
    results: list[TaskOutcome]
    total_metrics: ExecutionMetrics
    system_summary: str

    model_config = ConfigDict(frozen=True)

    def is_successful(self) -> bool:
        return all(result.status == TaskStatus.SUCCESS for result in self.results)

class PromptRegistry(BaseModel):
    """
    Represents a registry of prompts used in the validation process, mapping task IDs to their corresponding prompts.
    """
    loaded_prompts: dict[str, str]

    model_config = ConfigDict(frozen=True)

    def get_prompt(self, task_id: str) -> str:
        return self.loaded_prompts.get(task_id, "")