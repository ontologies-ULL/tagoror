"""
Global pytest configuration for live LLM integration tests.
"""
from pathlib import Path

import pytest

def pytest_addoption(parser):
    parser.addoption(
        "--live-models",
        action="store_true",
        default=False,
        help="Run real inference against local LLM models defined in .env to benchmark prompts."
    )

def pytest_sessionstart(session):
    if session.config.getoption("--live-models"):
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env")

def pytest_configure(config):
    config.addinivalue_line(
        "markers", "live_llm: mark test to run only when --live-models flag is provided"
    )

def pytest_collection_modifyitems(config, items):
    if config.getoption("--live-models"):
        live_items = [item for item in items if "live_llm" in item.keywords]
        model_order = {}
        for item in live_items:
            callspec = getattr(item, "callspec", None)
            model_name = (
                callspec.params.get("managed_model")
                if callspec is not None
                else None
            )
            if model_name is not None:
                model_order.setdefault(model_name, len(model_order))

        if model_order:
            def live_sort_key(item):
                callspec = getattr(item, "callspec", None)
                model_name = (
                    callspec.params.get("managed_model")
                    if callspec is not None
                    else None
                )
                return (
                    model_order.get(model_name, len(model_order)),
                    items.index(item),
                )

            live_items.sort(key=live_sort_key)
            live_ids = {id(item) for item in live_items}
            other_items = [item for item in items if id(item) not in live_ids]
            items[:] = other_items + live_items
            return

    if not config.getoption("--live-models"):
        skip_live = pytest.mark.skip(reason="Pass --live-models to execute tests against live LLMs")
        for item in items:
            if "live_llm" in item.keywords:
                item.add_marker(skip_live)
