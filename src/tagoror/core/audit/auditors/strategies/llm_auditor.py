import json
import asyncio

from tagoror.core.audit.auditors.entity_auditor import EntityAuditor
from tagoror.llm.retry import RetryableLLMClient
from tagoror.core.prompt_manager import PromptManager
from tagoror.core.audit_models import ExecutionSummary, TaskValidationContent
from tagoror.core.audit_models import ExecutionMetrics, TaskOutcome, TaskStatus
from tagoror.llm.llm_models import LLMPayload, LLMResponse
from tagoror.serialization.base_serializer import BaseSerializer
from tagoror.serialization.serializers.rdf_serializer import RdfXmlSerializer
from .consensus.non_consensus import ConsensusResolver, NonConsensus

from owlready2 import Thing, Ontology
from datetime import datetime, UTC
from aiolimiter import AsyncLimiter
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode, Tracer

class LLMEntityAuditor(EntityAuditor):
    """
    Concrete implementation of EntityAuditor that evaluates OWL individuals using a language model.
    """

    def __init__(self, 
                 model: RetryableLLMClient,
                 prompt_manager: PromptManager,
                 serializer: BaseSerializer = RdfXmlSerializer(),
                 consensus_resolver: ConsensusResolver = NonConsensus(), 
                 rate_limiter: AsyncLimiter | None = None,
                 user_input: str = "",
                 suite_name: str = "owl_validations",
                 model_name: str = "gemini-1.5-pro",
                 tracer: Tracer = trace.get_tracer("tagoror.LLMEntityAuditor"),
                 ) -> None:
        self.model = model
        self.prompt_manager = prompt_manager
        self.suite_name = suite_name
        self.model_name = model_name
        self.serializer = serializer
        self.user_input = user_input
        self.consensus_resolver = consensus_resolver
        self.rate_limiter = rate_limiter
        self._tracer = tracer

        self.temperatures = [0.0]
        self.allow_web_search = False
        self.enable_self_criticism = False
        self.task_delay_seconds = 0.0
        self.evaluation_suite = self.prompt_manager.get_suite_tasks(self.suite_name)

    async def run(
        self,
        individual: Thing,
        base_ontology: Ontology,
        cache_name: str | None = None,
    ) -> ExecutionSummary:
        """Evaluates all tasks in the suite for an OWL individual."""
        return await self._execute_suite(
            tasks = self.evaluation_suite,
            individual = individual,
            base_ontology = base_ontology,
            cache_name = cache_name,
            summary_label = f"Total tasks: {len(self.evaluation_suite)}.",
        )

    async def _execute_suite(
        self,
        tasks: dict[str, dict],
        individual: Thing,
        base_ontology: Ontology,
        cache_name: str | None,
        summary_label: str,
    ) -> ExecutionSummary:
        """Shared execution pipeline for running 1 or N tasks against an individual."""
        suite_config = self.prompt_manager.get_suite_config(self.suite_name)
        self.temperatures = suite_config.get("temperatures", self.temperatures)
        self.allow_web_search = suite_config.get("allow_web_search", self.allow_web_search)
        self.enable_self_criticism = suite_config.get("enable_self_criticism", self.enable_self_criticism)
        task_delay_seconds = float(suite_config.get("task_delay_seconds", 0.0))

        individual_response = await asyncio.to_thread(
            self.serializer.process_individual, individual
        )

        developer_prompt = ""
        if not cache_name:
            serialized_base_ontology = await asyncio.to_thread(
                self.serializer.process_ontology, base_ontology
            )
            developer_prompt = self.prompt_manager.get_assembled_system_prompt(
                serialized_base_ontology,
                with_base_ontology=True,
            )

        context_data = {
            "individual_response": individual_response,
            "user_input": self.user_input,
        }

        output = []
        total_metrics = ExecutionMetrics(duration_ms=0, cost=0.0, tokens_consumed=0)
        task_items = list(tasks.items())

        for task_index, (task_id, task_config) in enumerate(task_items, start=1):
            with self._tracer.start_as_current_span(f"Task {task_index}/{len(task_items)}: {task_id}") as span:
                outcomes, total_cost, total_tokens, max_duration = await self._run_task_branches(
                    task_id,
                    task_config,
                    context_data,
                    developer_prompt,
                    cache_name,
                    evaluation_id=f"{individual.name}:{task_id}",
                    individual_name=individual.name,
                )
                span.set_status(StatusCode.OK)
                
                output.extend(outcomes)
                total_metrics.cost += total_cost
                total_metrics.tokens_consumed += total_tokens
                total_metrics.duration_ms += max_duration

                if task_delay_seconds > 0 and task_index < len(task_items):
                    await asyncio.sleep(task_delay_seconds)

        return ExecutionSummary(
            individual_id=individual.name,
            timestamp=datetime.now(UTC).isoformat(),
            results=output,
            total_metrics=total_metrics,
            system_summary=f"Evaluated {individual.name}. {summary_label}",
        )

    async def _run_task_branches(
        self,
        task_id: str,
        task_config: dict,
        context_data: dict,
        developer_prompt: str,
        cache_name: str | None = None,
        evaluation_id: str | None = None,
        individual_name: str | None = None,
    ) -> tuple[list[TaskOutcome], float, int, int]:
        """
        Executes one task at each configured temperature, optionally resolving their outcomes.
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
        
        tasks = [
            self._run_temperature_branch(
                task_id=task_id,
                task_config=task_config,
                context_data=context_data,
                specific_temp=temperature,
                developer_prompt=developer_prompt,
                cache_name=cache_name,
                evaluation_id=evaluation_id,
                individual_name=individual_name,
            )
            for temperature in self.temperatures
        ]
        branch_results = await asyncio.gather(*tasks)

        outcomes_with_temps = [(res[0], res[1]) for res in branch_results]
        network_responses = [res[2] for res in branch_results]

        final_outcome = self.consensus_resolver.resolve(task_id, outcomes_with_temps)
        if final_outcome is None:
            fallback_outcome, _, fallback_response = (
                await self._run_temperature_branch(task_id, task_config, context_data, 0.0, developer_prompt, cache_name, evaluation_id, individual_name)
            )
            fallback_outcome.findings.insert(
                0,
                "[CONSENSUS FAILURE: Resolved by fallback execution at temp 0.0]",
            )
            final_outcome = [fallback_outcome.model_copy(
                update={"temperature": 0.0}
            )]
            network_responses.append(fallback_response)

        total_cost = 0.0
        total_tokens = 0
        max_duration = 0.0
        for resp in network_responses:
            total_cost += getattr(resp, "cost", 0.0)
            total_tokens += getattr(resp, "tokens_consumed", 0)
            max_duration = max(max_duration, getattr(resp, "duration_ms", 0.0))

        return final_outcome, total_cost, total_tokens, max_duration

    async def _run_temperature_branch(self,
                                      task_id: str,
                                      task_config: dict,
                                      context_data: dict,
                                      specific_temp: float,
                                      developer_prompt: str,
                                      cache_name: str | None = None,
                                      evaluation_id: str | None = None,
                                      individual_name: str | None = None,
                                      ) -> tuple[TaskOutcome, float, LLMResponse]:
        user_prompt = self.prompt_manager.build_task_prompt(
            task_config,
            context_data,
            default_self_criticism=self.enable_self_criticism
        )
        payload = LLMPayload(
            system_prompt = developer_prompt,
            user_prompt = user_prompt,
            allow_web_search = self.allow_web_search,
            temperature = specific_temp,
            cache_name = cache_name,
            ttl = 300,
            task_id = task_id,
            evaluation_id = evaluation_id,
            individual_name = individual_name,
            response_model=TaskValidationContent,
        )
        if self.rate_limiter:
            async with self.rate_limiter:
                response = await self.model.query(payload)
        else:
            response = await self.model.query(payload)

        outcome = self._parse_single_task_response(response, task_id)
        return outcome, specific_temp, response
    
    def _parse_single_task_response(self, response: LLMResponse, task_id: str) -> TaskOutcome:
        """
        Parser for the response of a single task, extracting the status and findings.
        """
        raw_text = response.raw_content.strip()
        if raw_text.startswith("```json"):
            raw_text = raw_text.removeprefix("```json").removesuffix("```").strip()

        status_val = TaskStatus.ERROR
        try:
            parsed_data = json.loads(raw_text)
            status_str = str(parsed_data.get("status", "error")).lower().strip()
            findings = parsed_data.get("findings", [])
            status_val = TaskStatus(status_str)

            return TaskOutcome(
                task_id = task_id,
                status = status_val,
                findings = findings, 
                parsed = response,
                rawResponse = raw_text
            )

        except (json.JSONDecodeError, ValueError) as error:
            return TaskOutcome(
                task_id=task_id,
                status=TaskStatus.ERROR,
                findings=[f"Error parsing JSON response: {error}", f"Raw: {raw_text}"],
                parsed=response,
                rawResponse=raw_text,
            )