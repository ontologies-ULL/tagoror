import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tagoror.exceptions import DotenvDependencyException


class EnvironmentManager:
    """Loads and exposes the application environment and live-model settings."""

    def __init__(
        self,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self._environ = environ

    def _source(self) -> Mapping[str, str]:
        return os.environ if self._environ is None else self._environ

    def load(
        self,
        env_file: str | Path | None = None,
        override: bool = False,
    ) -> bool:
        try:
            from dotenv import load_dotenv
        except ModuleNotFoundError as error:
            raise DotenvDependencyException() from error

        if env_file is not None:
            return load_dotenv(
                dotenv_path=Path(env_file),
                override=override,
            )
        return load_dotenv(override=override)

    def get(self, name: str, default: str | None = None) -> str | None:
        value = self._source().get(name)
        if value is None:
            return default
        value = value.strip()
        return value or default

    def has(self, name: str) -> bool:
        return name in self._source()

    def get_float(
        self,
        name: str,
        default: float | None = None,
    ) -> float | None:
        raw = self.get(name)
        if raw is None:
            return default
        try:
            return float(raw)
        except ValueError:
            return default

    def get_int(
        self,
        name: str,
        default: int | None = None,
    ) -> int | None:
        raw = self.get(name)
        if raw is None:
            return default
        try:
            return int(raw)
        except ValueError:
            return default

    @property
    def gemini_api_key(self) -> str | None:
        return self.get("GEMINI_API_KEY") or self.get("GOOGLE_API_KEY")

    @property
    def local_studio_host(self) -> str:
        host = self.get("LOCAL_STUDIO_HOST") or self.get("LOCAL_STUDIO_URL")
        normalized = (host or "http://127.0.0.1:1234").rstrip("/")
        if normalized.endswith("/api/v1"):
            normalized = normalized.removesuffix("/api/v1")
        elif normalized.endswith("/v1"):
            normalized = normalized.removesuffix("/v1")
        return normalized.rstrip("/")

    @property
    def local_studio_api_key(self) -> str:
        return self.get("LOCAL_STUDIO_API_KEY", "lm-studio") or "lm-studio"

    @property
    def local_studio_target_model(self) -> str:
        return self.get("LOCAL_STUDIO_MODEL", "") or ""

    @property
    def local_studio_max_params_b(self) -> float | None:
        return self.get_float("LOCAL_STUDIO_MAX_PARAMS_B")

    @property
    def local_studio_max_size_gb(self) -> float | None:
        return self.get_float("LOCAL_STUDIO_MAX_SIZE_GB")

    @property
    def local_studio_context_length(self) -> int | None:
        return self.get_int("LOCAL_STUDIO_CONTEXT_LENGTH")

    @property
    def local_studio_max_output_tokens(self) -> int | None:
        return self.get_int("LOCAL_STUDIO_MAX_OUTPUT_TOKENS")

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
        max_params = self.local_studio_max_params_b
        if (
            max_params is not None
            and isinstance(raw_item, Mapping)
        ):
            params = self.model_params_billions(raw_item)
            if params is not None and params > max_params:
                return False

        max_size_gb = self.local_studio_max_size_gb
        if (
            max_size_gb is not None
            and isinstance(raw_item, Mapping)
        ):
            size_bytes = raw_item.get("size_bytes")
            if isinstance(size_bytes, (int, float)):
                if size_bytes / 1_000_000_000 > max_size_gb:
                    return False
        return True


environment = EnvironmentManager()
