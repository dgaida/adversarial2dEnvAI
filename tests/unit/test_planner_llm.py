"""Tests for how the TaskPlanner sets up its language model."""

from unittest.mock import MagicMock, patch

import pytest
from llm_client import APIKeyNotFoundError

from custom_grid_env.env import CustomGridEnv
from custom_grid_env.planner import (
    API_KEY_GUIDE_URL,
    DEFAULT_API_CHOICE,
    DEFAULT_LLM,
    TaskPlanner,
)


@pytest.fixture
def env():
    return CustomGridEnv()


def _client_for(llm):
    """Returns a fake LLMClient that reports the given model as in use."""
    client = MagicMock()
    client.llm = llm
    return client


def test_defaults_to_kiconnect_gpt55(env):
    assert DEFAULT_API_CHOICE == "kiconnect"
    assert DEFAULT_LLM == "openai-gpt5.5"
    with patch("custom_grid_env.planner.LLMClient") as mock_cls:
        mock_cls.return_value = _client_for(DEFAULT_LLM)
        planner = TaskPlanner(env)

    kwargs = mock_cls.call_args.kwargs
    assert kwargs["api_choice"] == "kiconnect"
    assert kwargs["llm"] == "openai-gpt5.5"
    # GPT-5 models on KI Connect reject any temperature other than 1.
    assert kwargs["temperature"] == 1.0
    assert planner.llm_client is mock_cls.return_value
    assert planner.llm_error is None
    assert planner.llm_description == "openai-gpt5.5 via kiconnect"


def test_custom_provider_and_extra_kwargs_are_forwarded(env):
    with patch("custom_grid_env.planner.LLMClient") as mock_cls:
        mock_cls.return_value = _client_for("openai/gpt-oss-120b")
        planner = TaskPlanner(
            env,
            api_choice="groq",
            llm="openai/gpt-oss-120b",
            temperature=0.2,
            secrets_path="my.env",
        )

    kwargs = mock_cls.call_args.kwargs
    assert kwargs["api_choice"] == "groq"
    assert kwargs["llm"] == "openai/gpt-oss-120b"
    assert kwargs["temperature"] == 0.2
    assert kwargs["secrets_path"] == "my.env"
    assert planner.llm_client is not None


def test_use_llm_false_skips_client(env):
    with patch("custom_grid_env.planner.LLMClient") as mock_cls:
        planner = TaskPlanner(env, use_llm=False)
    mock_cls.assert_not_called()
    assert planner.llm_client is None


def test_rejects_silent_model_substitution(env):
    # llm_client falls back to the first listed model if the requested one is
    # missing. That substitute produced broken plans, so the planner refuses it.
    with patch("custom_grid_env.planner.LLMClient") as mock_cls:
        mock_cls.return_value = _client_for("allam-2-7b")
        planner = TaskPlanner(env, api_choice="groq", llm="qwen/qwen3-32b")

    assert planner.llm_client is None
    assert "qwen/qwen3-32b" in planner.llm_error
    assert "allam-2-7b" in planner.llm_error
    targets, message = planner.identify_targets("Besuche den Hund")
    assert targets == []
    assert "qwen/qwen3-32b" in message


def test_missing_key_points_to_guide(env):
    with patch(
        "custom_grid_env.planner.LLMClient",
        side_effect=APIKeyNotFoundError("kiconnect", "KICONNECT_API_KEY"),
    ):
        planner = TaskPlanner(env)

    assert planner.llm_client is None
    assert "KICONNECT_API_KEY" in planner.llm_error
    assert API_KEY_GUIDE_URL in planner.llm_error
    _, message = planner.identify_targets("Besuche den Hund")
    assert API_KEY_GUIDE_URL in message


def test_colab_gui_forwards_llm_settings():
    pytest.importorskip("ipywidgets")
    from custom_grid_env.colab_gui import ColabGUI

    with patch("custom_grid_env.planner.LLMClient") as mock_cls:
        mock_cls.return_value = _client_for("openai-gpt5.4-mini")
        gui = ColabGUI(api_choice="kiconnect", llm="openai-gpt5.4-mini")

    assert mock_cls.call_args.kwargs["llm"] == "openai-gpt5.4-mini"
    assert "openai-gpt5.4-mini via kiconnect" in gui.llm_status_label.value


def test_colab_gui_shows_why_llm_is_missing():
    pytest.importorskip("ipywidgets")
    from custom_grid_env.colab_gui import ColabGUI

    with patch(
        "custom_grid_env.planner.LLMClient",
        side_effect=APIKeyNotFoundError("kiconnect", "KICONNECT_API_KEY"),
    ):
        gui = ColabGUI()

    status = gui.llm_status_label.value
    assert "LLM not available" in status
    assert f"href='{API_KEY_GUIDE_URL}'" in status


def test_unknown_provider_does_not_blame_the_key(env):
    from llm_client import InvalidProviderError

    with patch(
        "custom_grid_env.planner.LLMClient",
        side_effect=InvalidProviderError("kiconect", ["kiconnect"]),
    ):
        planner = TaskPlanner(env, api_choice="kiconect")

    assert "kiconect" in planner.llm_error
    assert API_KEY_GUIDE_URL not in planner.llm_error


@pytest.fixture
def planner(env):
    with patch("custom_grid_env.planner.LLMClient") as mock_cls:
        mock_cls.return_value = _client_for(DEFAULT_LLM)
        yield TaskPlanner(env)


def test_rejected_key_points_to_guide(planner):
    class AuthenticationError(Exception):
        status_code = 401

    wrapped = RuntimeError("Chat completion failed")
    wrapped.__cause__ = AuthenticationError("Invalid API key")
    planner.llm_client.chat_completion.side_effect = wrapped

    targets, message = planner.identify_targets("Besuche den Hund")
    assert targets == []
    assert "invalid" in message
    assert API_KEY_GUIDE_URL in message


def test_network_error_is_reported(planner):
    planner.llm_client.chat_completion.side_effect = TimeoutError("timed out")
    targets, message = planner.identify_targets("Besuche den Hund")
    assert targets == []
    assert "timed out" in message
    assert API_KEY_GUIDE_URL not in message


@pytest.mark.parametrize("answer", ["", "   ", None])
def test_empty_answer_is_explained(planner, answer):
    planner.llm_client.chat_completion.return_value = answer
    targets, message = planner.identify_targets("Besuche den Hund")
    assert targets == []
    assert "empty answer" in message


def test_empty_task_skips_llm(planner):
    targets, message = planner.identify_targets("   ")
    assert targets == []
    planner.llm_client.chat_completion.assert_not_called()


def test_cells_outside_the_grid_are_dropped(planner):
    planner.llm_client.chat_completion.return_value = (
        "[[0, 1], [5, 5], [1, 2, 3], [-1, 0], [2, 2.5], [3, 4]]"
    )
    targets, message = planner.identify_targets("Besuche alles")
    assert targets == [(0, 1), (3, 4)]
    assert "[5, 5]" in message


def test_gui_plan_drops_old_plan_when_nothing_found():
    pytest.importorskip("ipywidgets")
    from custom_grid_env.colab_gui import ColabGUI

    with patch("custom_grid_env.planner.LLMClient") as mock_cls:
        mock_cls.return_value = _client_for(DEFAULT_LLM)
        gui = ColabGUI()

    gui.planner.llm_client.chat_completion.return_value = "[[0, 1]]"
    gui.task_input.value = "Besuche das rote Feld"
    gui._on_plan_click(None)
    assert gui.planned_targets[0] == (0, 1)
    assert not gui.plan_button.disabled

    gui.planner.llm_client.chat_completion.return_value = "Keine Ahnung."
    gui._on_plan_click(None)
    assert gui.planned_targets == []
    assert "No targets" in gui.target_status_area.children[0].value
    assert not gui.plan_button.disabled
