import asyncio

from aiolimiter import AsyncLimiter
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode, Tracer

from tagoror.core.audit.auditors.strategies.llm_auditor import LLMEntityAuditor
from tagoror.core.audit.orchestrator import EntityDispatcher
from tagoror.core.prompt_manager import PromptManager
from tagoror.environment import EnvironmentManager, environment
from tagoror.factory.base_factory import BaseFactoryLLM
from tagoror.llm.clients.llm_studio import LocalStudioClient
from tagoror.llm.config import BackoffStrategy, RetryPolicyConfig
from tagoror.llm.llm_models import ModelProfile
from tagoror.llm.retry import RetryableLLMClient


class LocalStudioFactory(BaseFactoryLLM):
    """Builds a dispatcher backed by a locally hosted LM Studio model."""

    def __init__(
        self,
        model: str,
        environment_manager: EnvironmentManager | None = None,
    ) -> None:
        super().__init__(model)
        self.environment_manager = environment_manager or environment

    def create_dispatcher(
        self,
        config: dict,
        api_key: str | None = None,
        tracer: Tracer | None = None,
    ) -> EntityDispatcher:
        active_tracer = tracer or trace.get_tracer(__name__)
        with active_tracer.start_as_current_span(
            "local_studio_factory.create_dispatcher"
        ) as span:
            model_name = self.model.removeprefix(
                f"{LocalStudioClient.provider}/"
            )
            profile = ModelProfile(
                provider=LocalStudioClient.provider,
                model_name=model_name,
                price_in_per_m=0.0,
                price_out_per_m=0.0,
                pricing_source="local",
            )
            span.set_attribute("llm.provider", LocalStudioClient.provider)
            span.set_attribute("llm.model", profile.model_name)
            span.set_status(Status(StatusCode.OK))

            base_llm = LocalStudioClient(
                profile,
                base_host=config.get(
                    "base_host",
                    self.environment_manager.local_studio_host,
                ),
                api_key=api_key or config.get(
                    "api_key",
                    self.environment_manager.local_studio_api_key,
                ),
                environment_manager=self.environment_manager,
            )
            llm_client = RetryableLLMClient(
                base_llm,
                RetryPolicyConfig(
                    max_retries=3,
                    delay_between_retries=1.0,
                    backoff_strategy=BackoffStrategy.EXPONENTIAL,
                ),
            )
            auditor = LLMEntityAuditor(
                model=llm_client,
                prompt_manager=PromptManager(
                    file_path=str(config["prompts_path"])
                ),
                consensus_resolver=None,
                rate_limiter=None,
                user_input=config.get("user_input", ""),
                suite_name=config.get("suite_name", "owl_validations"),
                model_name=config.get("model_name", profile.model_name),
            )
            concurrency = config.get("concurrency")
            semaphore = asyncio.Semaphore(concurrency) if concurrency else None
            return EntityDispatcher(strategy=auditor, tracer=active_tracer, semaphore=semaphore)
