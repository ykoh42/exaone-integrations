"""Model facts for the EXAONE API: https://docs.exaone.ai/ko/docs/k-exaone-2.5."""

from typing import cast

from langchain_core.language_models.model_profile import ModelProfile


def get_model_profile(model: str) -> ModelProfile | None:
    """Return a fresh profile for a known model, or None when its facts are unknown."""
    if model not in {"k-exaone", "k-exaone_v2.5"}:
        return None
    profile = {
        "max_input_tokens": 1_048_576 if model == "k-exaone" else 524_288,
        "text_inputs": True,
        "text_outputs": True,
        "image_inputs": False,
        "image_url_inputs": False,
        "image_tool_message": False,
        "pdf_tool_message": False,
        "pdf_inputs": False,
        "audio_inputs": False,
        "video_inputs": False,
        "image_outputs": False,
        "audio_outputs": False,
        "video_outputs": False,
        "reasoning_output": True,
        "reasoning_effort_levels": ["low", "high", "max"] if model == "k-exaone" else ["low", "medium", "high", "max"],
        "reasoning_effort_default": "max",
        "tool_calling": True,
        "tool_choice": True,
        "tool_call_streaming": True,
        "temperature": True,
    }
    # ModelProfile gains fields over time; do not advertise keys unknown to the
    # installed LangChain version, which warns on unrecognized profile fields.
    return cast(ModelProfile, {key: value for key, value in profile.items() if key in ModelProfile.__annotations__})
