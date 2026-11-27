from typing import Any

import instructor
from google import genai

from tagoror.llm.base_llm_client import BaseLLMClient
from tagoror.llm.llm_models import ModelProfile


class GeminiClient(BaseLLMClient):
    """
    Google Gemini adapter using BaseLLMClient's shared query lifecycle.
    """

    provider = "gemini"

    def __init__(self, profile: ModelProfile, api_key: str):
        super().__init__(profile)
        raw_client = genai.Client(api_key=api_key)
        self._instructor_client = instructor.from_genai(
            client=raw_client.aio,
            mode=instructor.Mode.GENAI_STRUCTURED_OUTPUTS,
        )

    @property
    def client(self) -> Any:
        return self._instructor_client
