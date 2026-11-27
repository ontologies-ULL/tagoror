from collections.abc import Mapping
from typing import Any

import httpx

from tagoror.environment import EnvironmentManager, environment


class LocalStudioModelResolver:
    """Discovers eligible LM Studio models and matches API model records."""

    _EMBEDDING_KEYWORDS = ("embed", "nomic", "bge-", "e5-", "gte-", "minilm")
    _MODEL_ID_KEYS = ("key", "id", "selected_variant", "model", "name")

    def __init__(
        self,
        base_host: str | None = None,
        api_key: str | None = None,
        environment_manager: EnvironmentManager | None = None,
    ) -> None:
        self._environment = environment_manager or environment
        self._base_host = (
            base_host or self._environment.local_studio_host
        ).rstrip("/")
        self._api_key = (
            api_key
            if api_key is not None
            else self._environment.local_studio_api_key
        )

    def resolve_target_models(self) -> list[str]:
        """Return configured, available non-embedding models within live limits."""
        if not self._server_is_active():
            return []

        configured_model = self._environment.local_studio_target_model
        if configured_model and configured_model.lower() != "all":
            requested = [
                model.strip()
                for model in configured_model.split(",")
                if model.strip()
            ]
            print("[Live] Target models: " + ", ".join(requested), flush=True)
        else:
            requested = None
            limits = []
            max_params = self._environment.local_studio_max_params_b
            max_size = self._environment.local_studio_max_size_gb
            if max_params:
                limits.append(f"max_params={max_params}B")
            if max_size:
                limits.append(f"max_size={max_size}GB")
            target_description = "all eligible models"
            if limits:
                target_description += " (" + ", ".join(limits) + ")"
            print(f"[Live] Target models: {target_description}", flush=True)

        response = httpx.get(
            f"{self._base_host}/api/v1/models",
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=2.0,
        )
        discovered = []
        if response.status_code == 200:
            data = response.json()
            models = (
                data.get("models", data.get("data", []))
                if isinstance(data, Mapping)
                else []
            )
            if isinstance(models, list):
                for item in models:
                    model_id = self._model_identifier(item)
                    if (
                        model_id
                        and not self.is_embedding_model(model_id, item)
                        and self.is_within_live_limits(model_id, item)
                        and (requested is None or model_id in requested)
                    ):
                        discovered.append(model_id)

        if discovered:
            discovered = list(dict.fromkeys(discovered))
            print(
                f"[Live] {len(discovered)} model(s) selected by the live benchmark",
                flush=True,
            )
            return discovered

        print("[Live] No eligible models found for the configured limits", flush=True)
        return []

    def is_within_live_limits(
        self,
        model_id: str,
        raw_item: Mapping[str, Any] | None = None,
    ) -> bool:
        return self._environment.model_within_live_limits(model_id, raw_item)

    @classmethod
    def is_embedding_model(
        cls,
        model_id: str,
        raw_item: Mapping[str, Any] | None = None,
    ) -> bool:
        lower_id = model_id.lower()
        if any(keyword in lower_id for keyword in cls._EMBEDDING_KEYWORDS):
            return True
        if isinstance(raw_item, Mapping):
            model_type = str(raw_item.get("type", "")).lower()
            architecture = str(raw_item.get("arch", "")).lower()
            return "embed" in model_type or "bert" in architecture
        return False

    @classmethod
    def find_model(
        cls,
        models: Any,
        model_id: str,
    ) -> Mapping[str, Any] | None:
        if not isinstance(models, list):
            return None
        for item in models:
            if (
                isinstance(item, Mapping)
                and cls._model_identifier(item) == model_id
            ):
                return item
        return None

    @classmethod
    def _model_identifier(cls, item: Any) -> str | None:
        if isinstance(item, str):
            return item
        if isinstance(item, Mapping):
            for key in cls._MODEL_ID_KEYS:
                value = item.get(key)
                if isinstance(value, str) and value:
                    return value
        return None

    def _server_is_active(self) -> bool:
        try:
            response = httpx.get(
                f"{self._base_host}/api/v1/models",
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=1.5,
            )
        except httpx.HTTPError:
            return False
        return response.status_code == 200
