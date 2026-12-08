"""Default model profiles and explicit LangChain overrides."""

import json
import warnings

import httpx
from langchain_core.language_models.model_profile import ModelProfile

from langchain_exaone import ChatEXAONE, _profiles


def test_known_profile_and_unsupported_modalities() -> None:
    profile = ChatEXAONE(api_key="synthetic").profile
    assert profile is not None
    assert profile["max_input_tokens"] == 1_048_576
    assert profile["text_inputs"] and profile["text_outputs"]
    assert profile["reasoning_output"] and profile["tool_calling"]
    assert profile["tool_choice"]
    if "tool_call_streaming" in ModelProfile.__annotations__:
        assert profile["tool_call_streaming"]
    if "reasoning_effort_levels" in ModelProfile.__annotations__:
        assert profile["reasoning_effort_levels"] == ["low", "high", "max"]
    if "reasoning_effort_default" in ModelProfile.__annotations__:
        assert profile["reasoning_effort_default"] == "max"
    assert profile["temperature"] is True
    assert all(
        profile[key] is False
        for key in (
            "image_inputs",
            "image_url_inputs",
            "image_tool_message",
            "pdf_tool_message",
            "pdf_inputs",
            "audio_inputs",
            "video_inputs",
            "image_outputs",
            "audio_outputs",
            "video_outputs",
        )
    )
    assert "max_output_tokens" not in profile
    assert "structured_output" not in profile


def test_unknown_models_have_no_inferred_profile() -> None:
    assert ChatEXAONE(model="unknown-model", api_key="synthetic").profile is None


def test_custom_endpoint_does_not_infer_hosted_profile_from_model_alias() -> None:
    model = ChatEXAONE(api_key="synthetic", base_url="http://server.example/v1")
    assert model.profile is None
    custom = (
        {"reasoning_effort_levels": ["none", "low"]}
        if "reasoning_effort_levels" in ModelProfile.__annotations__
        else {"max_input_tokens": 4096}
    )
    assert ChatEXAONE(api_key="synthetic", base_url="http://server.example/v1", profile=custom).profile == custom


def test_explicit_profile_replaces_defaults() -> None:
    custom = {"max_input_tokens": 4096, "tool_calling": False}
    assert ChatEXAONE(api_key="synthetic", profile=custom).profile == custom
    assert ChatEXAONE(api_key="synthetic", profile={}).profile == {}
    assert ChatEXAONE(api_key="synthetic", model="unknown-model", profile=custom).profile == custom


def test_default_profiles_are_not_shared_between_instances() -> None:
    first = ChatEXAONE(api_key="synthetic")
    second = ChatEXAONE(api_key="synthetic")
    first.profile["max_input_tokens"] = 4096
    assert second.profile["max_input_tokens"] == 1_048_576
    if "reasoning_effort_levels" in ModelProfile.__annotations__:
        first.profile["reasoning_effort_levels"].append("custom")
        assert second.profile["reasoning_effort_levels"] == ["low", "high", "max"]


def test_default_profile_only_includes_fields_supported_by_installed_langchain(monkeypatch) -> None:
    supported = {"max_input_tokens", "reasoning_output", "tool_calling"}
    monkeypatch.setattr(
        _profiles,
        "ModelProfile",
        type(
            "SupportedModelProfile",
            (),
            {
                "__annotations__": {
                    key: value for key, value in ModelProfile.__annotations__.items() if key in supported
                }
            },
        ),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        profile = ChatEXAONE(api_key="synthetic").profile

    assert profile == {"max_input_tokens": 1_048_576, "reasoning_output": True, "tool_calling": True}


def test_profile_is_not_sent_as_an_api_parameter() -> None:
    bodies: list[dict] = []

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Hello."},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        model = ChatEXAONE(api_key="synthetic", http_client=client)
        assert model.invoke("Hello.").text == "Hello."
    assert "profile" not in bodies[0]
    assert "max_input_tokens" not in bodies[0]


def test_legacy_model_profile_is_preserved() -> None:
    model = ChatEXAONE(model="k-exaone_v2.5", api_key="synthetic")
    assert model.model == "k-exaone_v2.5"
    assert model.profile["max_input_tokens"] == 524_288
