import json
import asyncio

from tagoror.core.audit.auditors.entity_auditor import EntityAuditor
from tagoror.llm.retry import RetryableLLMClient
from tagoror.core.prompt_manager import PromptManager 
from tagoror.core.audit_models import ExecutionSummary
from tagoror.core.audit_models import ExecutionMetrics, TaskOutcome, TaskStatus
from tagoror.llm.llm_models import LLMPayload
from tagoror.serialization.base_serializer import BaseSerializer 
from .majority_vote import ConsensusResolver
from .ontology_cache import OntologyCache

from owlready2 import Thing, Ontology
from datetime import datetime, timezone
from aiolimiter import AsyncLimiter
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

class LLMEntityAuditor(EntityAuditor):
    """
    Concrete implementation of EntityAuditor that evaluates OWL individuals using a language model.
    """

    def __init__(self, model: RetryableLLMClient, 
                 prompt_manager: PromptManager,
                 serializer: BaseSerializer,
                 consensus_resolver: ConsensusResolver,
                 rate_limiter: AsyncLimiter | None,
                 user_input: str = "",
                 suite_name: str = "owl_validations", 
                 model_name: str = "gemini-1.5-pro",
                 ) -> None:
        self.model = model
        self.prompt_manager = prompt_manager
        self.suite_name = suite_name
        self.model_name = model_name
        self.serializer = serializer
        self.user_input = user_input
        self.consensus_resolver = consensus_resolver
        self.rate_limiter = rate_limiter
       
        self.temperatures = [0.0]
        self.allow_web_search = False
        self.enable_self_criticism = False
        self.task_delay_seconds = 0.0
    
    async def setup_cache(self, base_ontology: Ontology, tracer: trace) -> str:
        """Creates the Context Cache before starting individual validations."""
        serialized_base_ontology = await asyncio.to_thread(self.serializer.process_ontology, base_ontology)
        developer_prompt = self.prompt_manager.get_assembled_system_prompt(serialized_base_ontology)
        base_client = getattr(self.model, "llm_client", self.model)
        span = tracer.start_as_current_span("llm_auditor.setup_cache")

        if hasattr(base_client, "create_context_cache"):
            with tracer.start_as_current_span("llm_auditor.create_context_cache") as span:
                try:
                    result = await base_client.create_context_cache(self.model_name, developer_prompt)
                    span.set_status(Status(StatusCode.OK))
                    span.set_attribute("llm.cache_name", result)
                    span.set_attribute("llm.model", self.model_name)
                    return result 
                except Exception as e:
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    span.record_exception(e)
                    return None
        return None

    async def teardown_cache(self, cache_name: str):
        """Destroys the Context Cache to prevent storage charges."""
        base_client = getattr(self.model, "llm_client", self.model)
        if hasattr(base_client, "delete_context_cache"):
            await base_client.delete_context_cache(cache_name)

    async def run(self, individual: Thing, base_ontology: Ontology, cache_name: str | None = None) -> ExecutionSummary:
        """
        Evaluates an OWL individual using a language model and returns an execution summary.

        Args:
            individual: The OWL individual extracted by OntologyExtractor.
            base_ontology: The base ontology for context.
            cache_name: The name of the context cache to use.
            tracer: The OpenTelemetry tracer for instrumentation.

        Returns:
            ExecutionSummary with results and aggregated real metrics.
        """
        evaluation_suite = self.prompt_manager.get_suite_tasks(self.suite_name)
        suite_config = self.prompt_manager.get_suite_config(self.suite_name)
        
        self.temperatures = suite_config.get("temperatures", self.temperatures)
        self.allow_web_search = suite_config.get("allow_web_search", self.allow_web_search)
        self.enable_self_criticism = suite_config.get("enable_self_criticism", self.enable_self_criticism)
        self.task_delay_seconds = float(suite_config.get("task_delay_seconds", 0.0))

        output = []
        total_metrics = ExecutionMetrics(duration_ms=0, cost=0.0, tokens_consumed=0)
        individual_response = await asyncio.to_thread(
            self.serializer.process_individual, individual
        )

        # TODO: Change with_base_ontology to True when the context cache is fully implemented
        developer_prompt = ""
        if not cache_name:
            serialized_base_ontology = await asyncio.to_thread(self.serializer.process_ontology, base_ontology)
            developer_prompt = self.prompt_manager.get_assembled_system_prompt(serialized_base_ontology, with_base_ontology=False)

        context_data = {
            "individual_response": individual_response, 
            "user_input": self.user_input,
        }
        # task_coroutines = [
        #     await self._run_task_with_consensus(task_id, task_config, context_data, developer_prompt)
        #     for task_id, task_config in self.prompt_manager.get_suite_tasks(self.suite_name).items()
        # ]

        output = []
        task_items = list(evaluation_suite.items())
        for task_index, (task_id, task_config) in enumerate(task_items, start=1):
            print(
                f"[Live] Task {task_index}/{len(task_items)}: {task_id}",
                flush=True,
            )
            final_outcome, total_cost, total_tokens, max_duration = await self._run_task_with_consensus(
                task_id,
                task_config,
                context_data,
                developer_prompt,
                evaluation_id=f"{individual.name}:{task_id}",
            )
            output.append(final_outcome)
            total_metrics.cost += total_cost
            total_metrics.tokens_consumed += total_tokens
            total_metrics.duration_ms += max_duration 
            
            if self.task_delay_seconds > 0:
                await asyncio.sleep(self.task_delay_seconds)

        # TODO: Uncommnet this after we have a better way to handle token input limits.
        # parallel_results = await asyncio.gather(*task_coroutines)

        #for final_outcome, total_cost, total_tokens, max_duration in parallel_results:
        #    output.append(final_outcome)
        #    total_metrics.cost += total_cost
        #    total_metrics.tokens_consumed += total_tokens
        #    total_metrics.duration_ms += max_duration 
            
        return ExecutionSummary(
            individual_id=individual.name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            results=output,
            total_metrics=total_metrics,
            system_summary=f"Evaluated {individual.name}. Total tasks: {len(evaluation_suite)}."        )

    async def run_task(
        self,
        task_id: str,
        individual: Thing,
        base_ontology: Ontology,
        cache_name: str | None = None,
        expected_status: TaskStatus | None = None,
    ) -> ExecutionSummary:
        """Evaluate one hallucination task without running unrelated suite tasks."""
        evaluation_suite = self.prompt_manager.get_suite_tasks(self.suite_name)
        if task_id not in evaluation_suite:
            raise ValueError(
                f"Unknown task '{task_id}' in suite '{self.suite_name}'."
            )

        suite_config = self.prompt_manager.get_suite_config(self.suite_name)
        self.temperatures = suite_config.get(
            "temperatures",
            self.temperatures,
        )
        self.allow_web_search = suite_config.get(
            "allow_web_search",
            self.allow_web_search,
        )
        self.enable_self_criticism = suite_config.get(
            "enable_self_criticism",
            self.enable_self_criticism,
        )

        individual_response = await asyncio.to_thread(
            self.serializer.process_individual,
            individual,
        )
        developer_prompt = ""
        if not cache_name:
            serialized_base_ontology = await asyncio.to_thread(
                self.serializer.process_ontology,
                base_ontology,
            )
            developer_prompt = self.prompt_manager.get_assembled_system_prompt(
                serialized_base_ontology,
                with_base_ontology=False,
            )

        context_data = {
            "individual_response": individual_response,
            "user_input": self.user_input,
        }
        final_outcome, total_cost, total_tokens, max_duration = (
            await self._run_task_with_consensus(
                task_id,
                evaluation_suite[task_id],
                context_data,
                developer_prompt,
                cache_name,
                evaluation_id=f"{individual.name}:{task_id}",
                expected_status=expected_status,
            )
        )

        return ExecutionSummary(
            individual_id=individual.name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            results=[final_outcome],
            total_metrics=ExecutionMetrics(
                duration_ms=max_duration,
                cost=total_cost,
                tokens_consumed=total_tokens,
            ),
            system_summary=(
                f"Evaluated {individual.name}. Task: {task_id}. "
                f"Model: {self.model_name}."
            ),
        )
    
    async def _run_task_with_consensus(self, 
                                       task_id: str, 
                                       task_config: dict, 
                                       context_data: dict, 
                                       developer_prompt: str, 
                                       cache_name: str | None = None,
                                       evaluation_id: str | None = None,
                                       expected_status: TaskStatus | None = None) -> tuple:
        """
        Executes a single task with multiple temperature branches and resolves the final outcome using consensus.
        Args:
            task_id: The unique identifier for the task.
            task_config: The configuration dictionary for the task.
            context_data: The context data to be used in the task prompt.
            developer_prompt: The system prompt to be used for the LLM.
            cache_name: Optional name of the context cache to use.
        """
        raw_prompt = task_config.get("prompt", "")
        if not raw_prompt:
            raise ValueError(f"Task {task_id} is missing a 'prompt'.")
            
        user_prompt = self.prompt_manager.build_task_prompt(
            task_config, 
            context_data, 
            default_self_criticism=self.enable_self_criticism
        )
        temperatures = task_config.get("temperatures", self.temperatures) 
        allow_web = task_config.get("allow_web_search", self.allow_web_search)

        async def _run_temperature_branch(temp: float):
            payload = LLMPayload(
                system_prompt=developer_prompt,
                user_prompt=user_prompt,
                allow_web_search=allow_web,
                temperature=temp,
                cache_name=cache_name,
                ttl=300,
                task_id=task_id,
                evaluation_id=evaluation_id,
                expected_status=expected_status,
            )
            if self.rate_limiter:
                async with self.rate_limiter:
                    response = await self.model.query(payload)
            else:
                response = await self.model.query(payload)
            
            outcome = self._parse_single_task_response(response, task_id)
            return outcome, temp, response

        branch_results = []
        for temperature in temperatures:
            branch_results.append(
                await _run_temperature_branch(temperature)
            )

        outcomes_with_temps = [(res[0], res[1]) for res in branch_results]
        network_responses = [res[2] for res in branch_results]
        
        final_outcome = self.consensus_resolver.resolve(task_id, outcomes_with_temps)

        if final_outcome is None:
            fallback_outcome, _, fallback_response = await _run_temperature_branch(0.0)
            
            fallback_outcome.findings.insert(0, "[CONSENSUS FAILURE: Resolved by fallback execution at temp 0.0]")
            final_outcome = fallback_outcome
            
            network_responses.append(fallback_response)

        total_cost = sum(getattr(resp, 'cost', 0.0) for resp in network_responses)
        total_tokens = sum(getattr(resp, 'tokens_consumed', 0) for resp in network_responses)
        max_duration = sum(getattr(resp, 'duration_ms', 0) for resp in network_responses)

        return final_outcome, total_cost, total_tokens, max_duration

    def _parse_single_task_response(self, response, task_id: str) -> TaskOutcome:
        """
        Parser for the response of a single task, extracting the status and findings.
        """
        raw_text = response.raw_content.strip()
        if raw_text.startswith("```json"):
            raw_text = raw_text.removeprefix("```json").removesuffix("```").strip()

        try:
            parsed_data = json.loads(raw_text)
            status_str = str(parsed_data.get("status", "failure")).lower().strip()
            
            if status_str in ["success", "compliant", "passed", "pass", "ok", "true"]:
                status_val = TaskStatus.SUCCESS
            elif status_str in ["failure", "failed", "non-compliant", "non_compliant", "error", "false"]:
                status_val = TaskStatus.FAILURE
            else:
                try:
                    status_val = TaskStatus(status_str)
                except ValueError:
                    status_val = TaskStatus.FAILURE
                    findings = parsed_data.get("findings", [])
                    findings.insert(0, f"[SYSTEM WARNING: Unrecognized status '{status_str}' returned by LLM, mapped to FAILURE]")
                    return TaskOutcome(
                        task_id=task_id,
                        status=status_val,
                        findings=findings,
                        rawResponse=raw_text
                    )

            return TaskOutcome(
                task_id=task_id,
                status=status_val,
                findings=parsed_data.get("findings", []),
                rawResponse=raw_text
            )
        except json.JSONDecodeError as error:
            return TaskOutcome(
                task_id=task_id,
                status=TaskStatus.FAILURE,
                findings=[f"Error parsing JSON response: {str(error)}", f"Raw: {raw_text}"],
                rawResponse=raw_text
            )
