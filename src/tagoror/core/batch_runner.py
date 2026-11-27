from tagoror.core.audit.orchestrator import EntityDispatcher 
from tagoror.llm.base_llm_client import BaseLLMClient
from opentelemetry.trace import Status, StatusCode, Span 
from opentelemetry import trace 
import traceback
from numpy import uint
from owlready2 import Thing, Ontology
from pathlib import Path

class BatchRunner:
    def __init__(self, orchestrator: EntityDispatcher, base_ontology: Ontology):
        self.orchestrator = orchestrator
        self._tracer = trace.get_tracer(__name__)
        self.base_ontology = base_ontology 

    async def run(self, times: uint, models: list[BaseLLMClient], target_dir: Path):
        span = self._tracer.start_as_current_span("validation_orchestrator.setup_cache")
        try:
            BatchRunner.check_parameters(times, models, span)
        except Exception as err:
            span.close()
            raise RuntimeWarning(err)

        for selected_model in models:
            for _ in times:
               
        span.close()


    @staticmethod
    def check_parameters(times: uint, models: list[str], span: Span) -> None: 
        if times < 1:
            error_msg = "Times of execution should be more than one"
            span.set_status(StatusCode.ERROR, error_msg)
            span.set_attribute("error.stacktrace", traceback.format_exc())
            raise RuntimeWarning(error_msg)

        if len(models) < 1:
            error_msg = "Has to exist at least one model to test it"
            span.set_status(StatusCode.ERROR, error_msg)
            span.set_attribute("error.stacktrace", traceback.format_exc())
            raise RuntimeWarning(error_msg)