import asyncio
import random
from typing import Any

from .base_llm_client import BaseLLMClient
from .config import BackoffStrategy, RetryPolicyConfig
from .llm_models import LLMPayload, LLMProviderResult, LLMResponse
from tagoror.exceptions import TransientNetworkException, LLMParseException

from opentelemetry.trace import Span

# TODO: DEPRECATED
class RetryableLLMClient(BaseLLMClient):
    """
    Proxy class that implements the BaseLLMClient interface and adds transparent
    resilience (retries) to any underlying LLM client.
    """

    def __init__(self, llm_client: BaseLLMClient, config: RetryPolicyConfig):
        self.llm_client = llm_client
        self.config = config
        self.provider = getattr(llm_client, "provider", None)
        super().__init__(llm_client.profile)

    @property
    def client(self) -> Any:
        """Forward access to the underlying instructor/async client."""
        return getattr(self.llm_client, "client", None)

    async def query(self, payload: LLMPayload) -> LLMResponse:
        max_attempts = self.config.max_retries
        for attempt in range(1, max_attempts + 1):
            try:
                return await self.llm_client.query(payload)
            except (TransientNetworkException, LLMParseException) as error:
                if attempt == max_attempts:
                    raise error
                delay = self._calculate_delay(attempt)
                await asyncio.sleep(delay)

        raise RuntimeError("The retry loop terminated unexpectedly.")

    async def _query_provider(
        self,
        payload: LLMPayload,
        span: Span,
    ) -> LLMProviderResult:
        return await self.llm_client._query_provider(payload, span)
    
    def _calculate_delay(self, attempt: int) -> float:
        base = self.config.delay_between_retries
        if self.config.backoff_strategy is BackoffStrategy.FIXED:
            return base
        exponential_delay = base * self.config.exponential_base**attempt
        if self.config.backoff_strategy is BackoffStrategy.JITTER:
            return random.uniform(base, exponential_delay)
        return exponential_delay
