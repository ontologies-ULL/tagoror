import json

import pytest

from tagoror.exceptions import UnknownModelException
from tagoror.llm.catalog import ModelCatalog
from tagoror.llm.llm_models import ModelProfile


def make_catalog(tmp_path, table):
    snapshot = tmp_path / "prices.json"
    snapshot.write_text(json.dumps(table), encoding="utf-8")
    return ModelCatalog(snapshot)


def test_resolves_pricing_for_arbitrary_provider(tmp_path):
    catalog = make_catalog(
        tmp_path,
        {
            "future_provider/model-x": {
                "input_cost_per_token": 0.000002,
                "output_cost_per_token": 0.000004,
                "rpm": 12,
                "max_input_tokens": 4096,
            }
        },
    )

    profile = catalog.resolve("future_provider/model-x")

    assert profile.provider == "future_provider"
    assert profile.model_name == "model-x"
    assert profile.price_in_per_m == 2
    assert profile.price_out_per_m == 4
    assert profile.requests_per_minute == 12


def test_model_without_pricing_is_rejected(tmp_path):
    catalog = make_catalog(tmp_path, {})

    with pytest.raises(UnknownModelException, match="not in the price table"):
        catalog.resolve("future_provider/model-x")


def test_model_without_both_prices_is_rejected(tmp_path):
    catalog = make_catalog(
        tmp_path,
        {"future_provider/model-x": {"input_cost_per_token": 0.000002}},
    )

    with pytest.raises(UnknownModelException, match="no usable token prices"):
        catalog.resolve("future_provider/model-x")


def test_registered_local_resolver_does_not_require_pricing(tmp_path):
    catalog = make_catalog(tmp_path, {})
    catalog.register_resolver(
        "local_test",
        lambda model_name: ModelProfile(
            provider="local_test",
            model_name=model_name,
            price_in_per_m=0.0,
            price_out_per_m=0.0,
            pricing_source="local",
        ),
    )

    profile = catalog.resolve("local_test/model-x")

    assert profile.provider == "local_test"
    assert profile.model_name == "model-x"
    assert profile.price_in_per_m == 0.0
    assert profile.price_out_per_m == 0.0


def test_configured_local_provider_uses_zero_cost(tmp_path):
    snapshot = tmp_path / "prices.json"
    snapshot.write_text("{}", encoding="utf-8")
    catalog = ModelCatalog(snapshot)

    profile = catalog.resolve("local_studio/model-x")

    assert profile.price_in_per_m == 0.0
    assert profile.price_out_per_m == 0.0
