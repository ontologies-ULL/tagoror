from unittest.mock import MagicMock, patch

from tagoror.environment import EnvironmentManager
from tagoror.llm.clients.llm_studio_model_resolver import LocalStudioModelResolver


def test_resolves_available_models_using_configured_limits():
    environment = EnvironmentManager(
        {
            "LOCAL_STUDIO_HOST": "http://lm-studio",
            "LOCAL_STUDIO_API_KEY": "test-key",
            "LOCAL_STUDIO_MODEL": "all",
            "LOCAL_STUDIO_MAX_PARAMS_B": "35",
        }
    )
    resolver = LocalStudioModelResolver(environment_manager=environment)
    active_response = MagicMock(status_code=200)
    models_response = MagicMock(
        status_code=200,
        json=lambda: {
            "models": [
                {"key": "qwen/small", "params_string": "7B"},
                {"key": "meta/large", "params_string": "70B"},
                {"key": "text/embedder", "type": "embedding"},
            ]
        },
    )

    with patch(
        "tagoror.llm.clients.llm_studio_model_resolver.httpx.get",
        side_effect=[active_response, models_response],
    ):
        assert resolver.resolve_target_models() == ["qwen/small"]


def test_finds_model_records_by_any_supported_identifier():
    models = [
        {"selected_variant": "qwen/model", "loaded_instances": [{"id": "instance"}]}
    ]

    assert LocalStudioModelResolver.find_model(models, "qwen/model") == models[0]
    assert LocalStudioModelResolver.find_model(models, "missing/model") is None
