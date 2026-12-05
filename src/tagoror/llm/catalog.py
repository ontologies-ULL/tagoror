"""
What the user picks is a *name* ("gemini/gemini-2.5-flash"); everything else
(price, rate limit, context window) is looked up here.

Key format follows LiteLLM's convention: "<provider>/<model>".
"""

import json
import urllib.request
from datetime import date
from pathlib import Path

from tagoror.exceptions import UnknownModelException
from tagoror.llm.llm_models import ModelProfile

class ModelCatalog:
    """
    Resolves a model name into a ModelProfile using a saved copy of the LiteLLM price table.
    """

    def __init__(
        self,
        snapshot_path: Path | None = Path(__file__).resolve().parent.parent / "config" / "model_prices.json",
    ) -> None:
        if snapshot_path is None:
            self._table = self.download_snapshot(snapshot_path)
        else:
            self._table = self._load_table(snapshot_path)
        saved_on = date.fromtimestamp(snapshot_path.stat().st_mtime).isoformat()
        self._source = f"litellm:{snapshot_path.name}@{saved_on}"
        self.PRICING_URL = (
            "https://raw.githubusercontent.com/BerriAI/litellm/refs/heads/main/model_prices_and_context_window.json"
        )
        self.TOKENS_PER_MILLION = 1_000_000

    def resolve(self, key: str) -> ModelProfile:
        """
        Generate the final ModelProfile to be accepted
        """
        provider, model_name = self._split(key)
        if provider in self._resolvers:
            return self._resolvers[provider](model_name)

        entry = self._table.get(key)
        price_in = entry.get("input_cost_per_token")
        price_out = entry.get("output_cost_per_token")
        if not isinstance(price_in, (int, float, None)) or not isinstance(price_out, (int, float, None)):
            raise UnknownModelException(f"'{key}' has no usable token prices in the pricing table.")
        if price_in is None or price_out is None:
            price_in = 0
            price_out = 0

        return ModelProfile(
            provider=provider,
            model_name=model_name,
            price_in_per_m=price_in * self.TOKENS_PER_MILLION,
            price_out_per_m=price_out * self.TOKENS_PER_MILLION,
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

    def download_snapshot(self, destination: Path) -> None:
        """Saves a fresh copy of the price table. Run it when you want to refresh prices."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(self.PRICING_URL, timeout=60) as response:
            data = response.read()
        if not isinstance(json.loads(data), dict):
            raise ValueError("The downloaded pricing table must contain a JSON object.")
        temp = destination.with_suffix(".tmp")
        temp.write_bytes(data)
        temp.replace(destination)

    def _split(self, key: str) -> tuple[str, str]:
        provider_name, _, model_name = key.partition("/")
        if not provider_name or not model_name:
            raise UnknownModelException(
                f"'{key}' must look like '<provider>/<model>', e.g. "
                "'gemini/gemini-2.5-flash'."
            )
        return provider_name, model_name
