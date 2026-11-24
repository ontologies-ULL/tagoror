"""
What the user picks is a *name* ("gemini/gemini-2.5-flash"); everything else
(price, rate limit, context window) is looked up here.

Key format follows LiteLLM's convention: "<provider>/<model>".
"""

import difflib
import json
import urllib.request
from datetime import date
from pathlib import Path
from collections.abc import Callable

from tagoror.exceptions import UnknownModelException
from tagoror.llm.llm_models import ModelProfile

PRICING_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
)
TOKENS_PER_MILLION = 1_000_000

ProfileResolver = Callable[[str], ModelProfile]


class ModelCatalog:
    """Resolves a model name into a ModelProfile using a saved copy of the LiteLLM price table."""

    def __init__(
        self,
        snapshot_path: Path,
        local_providers: tuple[str, ...] = ("local_studio",),
    ) -> None:
        self._table = self._load_table(snapshot_path)
        saved_on = date.fromtimestamp(snapshot_path.stat().st_mtime).isoformat()
        self._source = f"litellm:{snapshot_path.name}@{saved_on}"
        self._resolvers: dict[str, ProfileResolver] = {}
        for provider in local_providers:
            self.register_resolver(
                provider,
                lambda model_name, provider=provider: ModelProfile(
                    provider=provider,
                    model_name=model_name,
                    price_in_per_m=0.0,
                    price_out_per_m=0.0,
                    pricing_source="local",
                ),
            )

    def register_resolver(self, provider: str, resolver: ProfileResolver) -> None:
        """Registers provider-specific profile construction without coupling the catalog to a provider list."""
        if not provider or not callable(resolver):
            raise ValueError("Provider and resolver are required.")
        self._resolvers[provider] = resolver

    def resolve(self, key: str) -> ModelProfile:
        provider, model_name = self._split(key)
        if provider in self._resolvers:
            return self._resolvers[provider](model_name)

        entry = self._table.get(key)
        if not isinstance(entry, dict):
            raise UnknownModelException(self._not_found_message(provider, model_name))

        price_in = entry.get("input_cost_per_token")
        price_out = entry.get("output_cost_per_token")
        if not isinstance(price_in, (int, float)) or not isinstance(price_out, (int, float)):
            raise UnknownModelException(f"'{key}' has no usable token prices in the pricing table.")

        return ModelProfile(
            provider=provider,
            model_name=model_name,
            price_in_per_m=price_in * TOKENS_PER_MILLION,
            price_out_per_m=price_out * TOKENS_PER_MILLION,
            requests_per_minute=entry.get("rpm"),
            context_window=entry.get("max_input_tokens"),
            deprecation_date=entry.get("deprecation_date"),
            pricing_source=self._source,
        )

    @staticmethod
    def _load_table(path: Path) -> dict:
        table = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(table, dict):
            raise ValueError(f"Pricing snapshot at {path} must contain a JSON object.")
        return table
 
    @staticmethod
    def ensure_snapshot(path: Path) -> None:
        """Makes sure a usable copy of the price table is at `path`: downloads it if it is missing, empty or corrupted."""
        try:
            ModelCatalog._load_table(path)
        except (FileNotFoundError, ValueError):
            ModelCatalog.download_snapshot(path)
 
    @staticmethod
    def download_snapshot(destination: Path) -> None:
        """Saves a fresh copy of the price table. Run it when you want to refresh prices."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(PRICING_URL, timeout=60) as response:
            data = response.read()
        if not isinstance(json.loads(data), dict):
            raise ValueError("The downloaded pricing table must contain a JSON object.")
        temp = destination.with_suffix(".tmp")
        temp.write_bytes(data)
        temp.replace(destination)

    @staticmethod
    def _split(key: str) -> tuple[str, str]:
        provider_name, _, model_name = key.partition("/")
        if not provider_name or not model_name:
            raise UnknownModelException(
                f"'{key}' must look like '<provider>/<model>', e.g. "
                "'gemini/gemini-2.5-flash'."
            )
        return provider_name, model_name

    def _not_found_message(self, provider: str, model_name: str) -> str:
        known = [
            key.removeprefix(f"{provider}/")
            for key in self._table
            if key.startswith(f"{provider}/")
        ]
        close = difflib.get_close_matches(model_name, known, n=3)
        hint = f" Did you mean: {close}?" if close else ""
        return f"'{provider}/{model_name}' is not in the price table.{hint}"
