"""
The ONLY place that knows how to assemble the objects. It is what `run_batch` in
main.py does today, moved out so main.py and the tests share it.
"""

from collections.abc import Callable, Mapping
from pathlib import Path

from aiolimiter import AsyncLimiter
from opentelemetry import trace

from tagoror.core.audit.audit_service import OntologyAuditor
from tagoror.core.audit.auditors.strategies.llm_auditor import LLMEntityAuditor
from tagoror.core.audit.auditors.strategies.majority_vote import ConsensusResolver
from tagoror.core.audit.orchestrator import EntityDispatcher
from tagoror.core.prompt_manager import PromptManager
from tagoror.llm.base_llm_client import BaseLLMClient
from tagoror.llm.clients.gemini import GeminiClient
from tagoror.llm.clients.llm_studio import LocalStudioClient
from tagoror.llm.config import BackoffStrategy, RetryPolicyConfig
from tagoror.llm.llm_models import ModelProfile
from tagoror.llm.retry import RetryableLLMClient
from tagoror.serialization.serializers.turtle_serializer import TurtleSerializer
from tagoror.environment import EnvironmentManager, environment


class AuditServiceFactory:
    def __init__(
        self,
        prompts_path: Path,
        suite_name: str = "owl_validations",
        client_factories: Mapping[
            str, Callable[[ModelProfile], BaseLLMClient]
        ] | None = None,
        environment_manager: EnvironmentManager | None = None,
    ) -> None:
        self._prompts_path = prompts_path
        self._suite_name = suite_name
        self._environment = environment_manager or environment
        self._client_factories = dict(
            {
                GeminiClient.provider: self._create_gemini_client,
                LocalStudioClient.provider: LocalStudioClient,
            }
            if client_factories is None
            else client_factories
        )

    def create_client(self, profile: ModelProfile) -> BaseLLMClient:
        """
        Creates the registered client for the provider in the model profile.
        """
        try:
            client_factory = self._client_factories[profile.provider]
        except KeyError:
            raise ValueError(f"No client registered for provider '{profile.provider}'.") from None
        return client_factory(profile)

    def _create_gemini_client(self, profile: ModelProfile) -> GeminiClient:
        api_key = self._environment.gemini_api_key
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY to use Gemini.")
        return GeminiClient(profile, api_key=api_key)

    def create_service(
        self, client: BaseLLMClient, profile: ModelProfile, user_input: str
    ) -> OntologyAuditor:
        """
        Creates an OntologyAuditService with the given LLM client and model profile.
        """
        limiter = (
            AsyncLimiter(max_rate=profile.requests_per_minute, time_period=60)
            if profile.requests_per_minute
            else None 
        )
        retrying_client = RetryableLLMClient(
            client,
            RetryPolicyConfig(
                max_retries=3,
                delay_between_retries=1,
                backoff_strategy=BackoffStrategy.EXPONENTIAL,
            ),
        )
        auditor = LLMEntityAuditor(
            model=retrying_client,
            prompt_manager=PromptManager(file_path=str(self._prompts_path)),
            serializer=TurtleSerializer(tracer=trace.get_tracer(__name__)),
            consensus_resolver=ConsensusResolver(),
            rate_limiter=limiter,
            user_input=user_input,
            suite_name=self._suite_name,
            model_name=profile.model_name,
        )
        return OntologyAuditor(EntityDispatcher(strategy=auditor))
