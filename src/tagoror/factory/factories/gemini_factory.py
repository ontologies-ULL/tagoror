from aiolimiter import AsyncLimiter

from tagoror.core.audit.auditors.strategies.consensus.majority_vote import ConsensusResolver
from tagoror.core.prompt_manager import PromptManager
from tagoror.factory.base_factory import BaseFactoryLLM
from tagoror.core.audit.orchestrator import EntityDispatcher
from tagoror.core.audit.auditors.strategies.llm_auditor import LLMEntityAuditor
from tagoror.llm.catalog import ModelCatalog
from tagoror.llm.clients.gemini import GeminiClient
from tagoror.llm.retry import RetryableLLMClient, RetryPolicyConfig 
from opentelemetry.trace import Span, StatusCode, Tracer
from opentelemetry import trace
import re

class GeminiFactory(BaseFactoryLLM):
    def __init__(self, model: str):
        super().__init__(model)

    def create_dispatcher(
            self, 
            config: dict, 
            api_key: str, 
            trace: Tracer = trace.get_trace(__file__)
        ) -> EntityDispatcher:
        span = trace.start_as_current_span("gemini_factory.create_dispatcher")
        catalog = ModelCatalog()
        span.set_attribute("constructing the model profile")
        profile = catalog.resolve(self.model)
        span.set_status(StatusCode.OK, "model profile constructed")

        base_llm = GeminiClient(profile, api_key)
        llm_client = RetryableLLMClient(base_llm, RetryPolicyConfig(max_retries=3, delay_between_retries=1.0, backoff_strategy=BackoffStrategy.EXPONENTIAL))
        span.set_status(StatusCode.OK, "gemini class constructed") 
        
        auditor = LLMEntityAuditor(
            model=llm_client,
            prompt_manager=PromptManager(file_path=str(config["prompts_path"])),
            serializer=None,
            consensus_resolver=None,
            rate_limiter=AsyncLimiter(max_rate=config["rate_limit"], time_period=60),
            user_input=config["user_input"],
            suite_name="owl_validations",
            model_name=config["model_name"]
        )
        return EntityDispatcher(strategy=auditor)
