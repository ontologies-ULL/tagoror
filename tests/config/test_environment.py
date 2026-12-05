import sys

import pytest

from tagoror.environment import EnvironmentManager
from tagoror.exceptions import DotenvDependencyException


def test_default_environment_manager_uses_process_environment(monkeypatch):
    monkeypatch.setenv("TAGOROR_TEST_VALUE", "configured")

    assert EnvironmentManager().get("TAGOROR_TEST_VALUE") == "configured"


def test_environment_get_preserves_live_model_limit_values():
    manager = EnvironmentManager({
        "LOCAL_STUDIO_HOST": "http://localhost:1234/v1/",
        "LOCAL_STUDIO_API_KEY": "test-key",
        "LOCAL_STUDIO_MODEL": "all",
        "LOCAL_STUDIO_MAX_PARAMS_B": "35",
        "LOCAL_STUDIO_MAX_SIZE_GB": "20.5",
        "LOCAL_STUDIO_CONTEXT_LENGTH": "32768",
    })

    assert manager.local_studio_host == "http://localhost:1234"
    assert manager.local_studio_api_key == "test-key"
    assert manager.local_studio_target_model == "all"
    assert manager.local_studio_max_params_b == "35"
    assert manager.local_studio_max_size_gb == "20.5"
    assert manager.local_studio_context_length == "32768"
    assert manager.local_studio_max_output_tokens is None
    unset_limit = EnvironmentManager({"LOCAL_STUDIO_MAX_PARAMS_B": "None"})
    assert unset_limit.local_studio_max_params_b == "None"
    assert unset_limit.model_within_live_limits(
        "large/model",
        {"params_string": "70B"},
    )


def test_model_params_billions_parses_metadata():
    assert EnvironmentManager.model_params_billions(
        {"params_string": "35B-A3B"}
    ) == 35.0
    assert EnvironmentManager.model_params_billions(
        {"params_string": "70B"}
    ) == 70.0
    assert EnvironmentManager.model_params_billions(
        {"params_string": "unknown"}
    ) is None


def test_model_live_limits_exclude_large_models():
    manager = EnvironmentManager({
        "LOCAL_STUDIO_MAX_PARAMS_B": "35",
        "LOCAL_STUDIO_MAX_SIZE_GB": "20",
    })

    assert manager.model_within_live_limits(
        "small/model",
        {"params_string": "7B", "size_bytes": 15_000_000_000},
    )
    assert not manager.model_within_live_limits(
        "large/model",
        {"params_string": "70B", "size_bytes": 80_000_000_000},
    )


def test_missing_dotenv_dependency_raises_explicit_error(monkeypatch):
    manager = EnvironmentManager({})
    monkeypatch.setitem(sys.modules, "dotenv", None)

    with pytest.raises(DotenvDependencyException, match="python-dotenv"):
        manager.load()
