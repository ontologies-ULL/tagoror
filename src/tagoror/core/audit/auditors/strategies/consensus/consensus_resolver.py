from tagoror.core.audit_models import TaskOutcome
from abc import ABC, abstractmethod 

class ConsensusResolver:
    @abstractmethod
    def resolve(self, task_id: str, branch_results: list[tuple[TaskOutcome, float]]) -> list[TaskOutcome] | None:
        pass