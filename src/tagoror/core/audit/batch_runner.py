import os

from tagoror.factory.base_factory import BaseFactoryLLM
from tagoror.core.audit_models import ExecutionSummary
from tagoror.core.audit.extractor import OntologyExtractor
from opentelemetry import trace
from opentelemetry.trace import StatusCode, Span
from pathlib import Path
from numpy import uint

class BatchRunner:
    def __init__(self, base_path: Path | None = None):
        self._tracer = trace.get_tracer(__name__)
        self._base_ontology_path = base_path

    async def run(
        self,
        factories: list[BaseFactoryLLM],
        config: dict,
        target_dir: Path,
        target_extension: str = ".rdf",
        times: uint = 1,
    ) -> list[list[ExecutionSummary]]:
        with self._tracer.start_as_current_span("batch_runner.setup") as span:
            if not target_extension.startswith("."):
                target_extension = "." + target_extension
            try:
                BatchRunner.check_parameters(times, factories, span)
                BatchRunner.check_files(target_dir, target_extension, span)
            except Exception as err:
                raise RuntimeWarning(err)

            all_files = sorted(target_dir.glob(f"*{target_extension}"))
            try:
                return await self.run_batch(all_files, times, factories, config)
            except Exception as err:
                span.set_status(StatusCode.ERROR, str(err))
                return []

    async def run_batch(
        self,
        all_files: list[Path],
        times: uint,
        factories: list[BaseFactoryLLM],
        config: dict,
    ) -> list[list[ExecutionSummary]]:
        result = []
        if self._base_ontology_path is not None:
            OntologyExtractor.set_base_ontology(self._base_ontology_path)
        for factory in factories:
            with self._tracer.start_as_current_span("batch_runner.building_models_profiles") as span:
                orchestrator = factory.create_dispatcher(config=config, tracer=self._tracer)
                span.set_status(StatusCode.OK)

            for file in all_files:
                with self._tracer.start_as_current_span("batch_runner.extract_entities") as span:
                    span.set_attribute("ontology.file_path", str(file))
                    individuals = OntologyExtractor.extract(file)
                    span.add_event("individuals_extracted", {"count": len(individuals)})
                    base_ontology = OntologyExtractor.get_base_ontology()
                    base_ontology_text = OntologyExtractor.get_base_ontology_text()
                    span.add_event("base_ontology_loaded", {"length": len(base_ontology_text)})
                    span.set_status(StatusCode.OK)

                for i in range(times):
                    with self._tracer.start_as_current_span(f"batch_runner.run_batch_{i}") as span:
                        batch_out = await orchestrator.process(individuals, base_ontology)
                        span.add_event(f"{i} times processed entities", {"count": len(batch_out)})
                        result.append(batch_out)
                        span.set_status(StatusCode.OK)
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
