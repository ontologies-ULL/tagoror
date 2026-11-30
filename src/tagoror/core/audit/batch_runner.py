import traceback
import os

from tagoror.factory.base_factory import BaseFactoryLLM 
from tagoror.core.audit_models import ExecutionSummary
from tagoror.core.audit.extractor import OntologyExtractor
from tagoror.llm.base_llm_client import BaseLLMClient
from opentelemetry import trace 
from opentelemetry.trace import StatusCode, Span
from pathlib import Path
from numpy import uint
from owlready2 import Thing, Ontology

class BatchRunner:
    def __init__(self, factory: BaseFactoryLLM):
        self._factory = factory 
        self._tracer = trace.get_tracer(__name__)

    async def run(self, 
                  models: list[str], 
                  target_dir: Path,
                  target_extension: str = ".rdf",
                  times: uint = 1, 
                  ) -> list[list[ExecutionSummary]]:
        """
        Centralized runner to execute many times by the user (by default 1).
        """
        with self._tracer.start_as_current_span("batch_runner.setup") as span:
            if not target_extension.startswith("."):
                target_extension = "." + target_extension 
            try:
                BatchRunner.check_parameters(times, models, span)
                BatchRunner.check_files(target_dir, target_extension, span)
            except Exception as err:
                raise RuntimeWarning(err)

            all_files = target_dir.glob(f"*{target_extension}")

            result = []
            try:
                result = await self.run_batch(all_files, times, models)
            except Exception as err:
                span.set_status(StatusCode.ERROR, err)
                return []
            return result

    async def run_batch(self, all_files: list[Path], times: uint, models: list[str]) -> list[list[ExecutionSummary]]:
        result = []
        for selected_model in models:
            span = self._tracer.start_as_current_span(f"batch_runner.building_models_profiles")
            orchestrator = self._factory.create_dispatcher(selected_model) 
            for file in all_files:
                span = self._tracer.start_as_current_span(f"batch_runner.extract_entities")
                individuals = OntologyExtractor.extract(file)
                base_ontology = OntologyExtractor.get_base_ontology()
                
                for i in range(times):
                    span = self._tracer.start_as_current_span(f"batch_runner.run_batch_{i}")
                    result.append(await orchestrator.process(individuals, base_ontology))
                    span.end()
        return result

    @staticmethod
    def check_files(dir: Path, extension: str, span: Span) -> None:
        if not dir.exists():
            error_msg = f"There is no directory named as {dir}"
            span.set_status(StatusCode.ERROR, error_msg)
            raise RuntimeError(error_msg)
        
        with os.scandir(dir) as entries: 
            if not any(entry.is_file() and entry.name.endswith(extension) for entry in entries):
                error_msg = f"No files found with extension {extension}"
                span.set_status(StatusCode.ERROR, error_msg)
                raise RuntimeError(error_msg)

    @staticmethod
    def check_parameters(times: uint, models: list[str], span: Span) -> None: 
        if times < 1:
            error_msg = "Times of execution should be more than one"
            span.set_status(StatusCode.ERROR, error_msg)
            raise RuntimeWarning(error_msg)

        if len(models) < 1:
            error_msg = "Has to exist at least one model to test it"
            span.set_status(StatusCode.ERROR, error_msg)
            raise RuntimeWarning(error_msg)