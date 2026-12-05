import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from dotenv import dotenv_values

from typing import Self


class EnvironmentManager:
    """Loads and exposes the application environment and live-model settings."""
    _environ: Mapping[str, str]

    def __init__(self, environ: Mapping[str, str] | None = None) -> None:
        self._environ = os.environ if environ is None else environ

    def load(self, env_file: str | Path = ".env", override: bool = False) -> Self:
        if not Path(env_file).exists():
            return self
        result = dotenv_values(Path(env_file))
        if override:
            self._environ = result
        return self

    def get(self, name: str, default: Any | None = None) -> str | float | int | None:
        return self._environ.get(name, default)

    @property
    def gemini_api_key(self) -> str | None:
        return self.get("GEMINI_API_KEY") or self.get("GOOGLE_API_KEY")

    @property
    def local_studio_host(self) -> str:
        host = self.get("LOCAL_STUDIO_HOST") or self.get("LOCAL_STUDIO_URL")
        normalized = str(host or "http://127.0.0.1:1234").rstrip("/")
        for suffix in ("/api/v1", "/v1"):
            if normalized.endswith(suffix):
                normalized = normalized.removesuffix(suffix)
                break
        return normalized

    @property
    def local_studio_api_key(self) -> str:
        return self.get("LOCAL_STUDIO_API_KEY", "lm-studio") or "lm-studio"

    @property
    def local_studio_target_model(self) -> str:
        return self.get("LOCAL_STUDIO_MODEL", "") or ""

    @property
    def local_studio_max_params_b(self) -> str | float | int | None:
        return self.get("LOCAL_STUDIO_MAX_PARAMS_B")

    @property
    def local_studio_max_size_gb(self) -> str | float | int | None:
        return self.get("LOCAL_STUDIO_MAX_SIZE_GB")

    @property
    def local_studio_context_length(self) -> str | float | int | None:
        return self.get("LOCAL_STUDIO_CONTEXT_LENGTH")

    @property
    def local_studio_max_output_tokens(self) -> str | float | int | None:
        return self.get("LOCAL_STUDIO_MAX_OUTPUT_TOKENS")

    @staticmethod
    def _as_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def model_params_billions(raw_item: Mapping[str, Any] | None) -> float | None:
        if not isinstance(raw_item, Mapping):
            return None
        params = str(raw_item.get("params_string") or "")
        match = re.search(r"(\d+(?:\.\d+)?)\s*[bB]", params)
        return float(match.group(1)) if match else None

    def model_within_live_limits(
        self,
        model_id: str,
        raw_item: Mapping[str, Any] | None = None,
    ) -> bool:
        del model_id
        max_params = self._as_float(self.local_studio_max_params_b)
        if max_params is not None and isinstance(raw_item, Mapping):
            params = self.model_params_billions(raw_item)
            if params is not None and params > max_params:
                return False

        max_size_gb = self._as_float(self.local_studio_max_size_gb)
        if max_size_gb is not None and isinstance(raw_item, Mapping):
            size_bytes = raw_item.get("size_bytes")
            if isinstance(size_bytes, (int, float)):
                if size_bytes / 1_000_000_000 > max_size_gb:
                    return False
        return True

environment = EnvironmentManager()
