from tagoror.core.audit_models import TaskOutcome

from .consensus_resolver import ConsensusResolver

class NonConsensus(ConsensusResolver):
    def resolve(self, task_id: str, branch_results: list[tuple[TaskOutcome, float]]) -> list[TaskOutcome] | None:
        result = []
        for i in branch_results:
            result.append(i[0])
        return result