from opentelemetry.trace import Tracer

from tagoror.core.audit.orchestrator import EntityDispatcher
from abc import abstractmethod, ABC

class BaseFactoryLLM(ABC):
    def __init__(self, model: str):
        self.model = model

    @abstractmethod
    def create_dispatcher(
        self,
        config: dict,
        api_key: str | None = None,
        tracer: Tracer | None = None,
        ) -> EntityDispatcher:
        pass
        