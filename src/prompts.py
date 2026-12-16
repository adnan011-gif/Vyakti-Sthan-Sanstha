"""Prompt templates and chat-formatting helpers for Hindi NER JSON extraction."""

from __future__ import annotations

import inspect
import json
from typing import Any

SYSTEM_PROMPT = (
    "You are an expert Hindi Named Entity Recognition (NER) system. "
    "Extract all named entities from the given Hindi sentence and return ONLY a single valid JSON object "
    'with exact schema {"entities": [{"text": "<exact span from sentence>", "type": "PER|ORG|LOC"}]}. '
    "Allowed entity types: PER (person), ORG (organisation), LOC (location). "
    'If there are no named entities, return {"entities": []}. '
    "Do not include markdown code fences, explanations, or extra keys."
)

# Handcrafted Hindi few-shot examples for the untuned base-model baseline (never drawn from naamapadam).
FEW_SHOT_EXAMPLES: tuple[tuple[str, dict[str, list[dict[str, str]]]], ...] = (
    (
        "रमेश शर्मा ने भारतीय स्टेट बैंक की पटना शाखा में काम शुरू किया ।",
        {
            "entities": [
                {"text": "रमेश शर्मा", "type": "PER"},
                {"text": "भारतीय स्टेट बैंक", "type": "ORG"},
                {"text": "पटना", "type": "LOC"},
            ]
        },
    ),
    (
        "सुनीता वर्मा कल जयपुर से इसरो के कार्यक्रम में शामिल हुईं ।",
        {
            "entities": [
                {"text": "सुनीता वर्मा", "type": "PER"},
                {"text": "जयपुर", "type": "LOC"},
                {"text": "इसरो", "type": "ORG"},
            ]
        },
    ),
    (
        "आज सुबह से हल्की बारिश हो रही है और मौसम सुहावना है ।",
        {"entities": []},
    ),
)


def build_user_turn(sentence: str) -> str:
    """Format a single Hindi sentence prompt."""
    return f"Sentence: {sentence}\nJSON:"


def build_inference_messages(sentence: str, few_shot: bool = False) -> list[dict[str, str]]:
    """Build chat messages for zero-shot (SFT / fine-tuned) or few-shot (baseline) inference."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if few_shot:
        for ex_sent, ex_json in FEW_SHOT_EXAMPLES:
            messages.append({"role": "user", "content": build_user_turn(ex_sent)})
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(ex_json, ensure_ascii=False),
                }
            )
    messages.append({"role": "user", "content": build_user_turn(sentence)})
    return messages


def build_sft_messages(sentence: str, target_json_str: str) -> list[dict[str, str]]:
    """Build full chat messages (prompt + target completion) for supervised fine-tuning."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_turn(sentence)},
        {"role": "assistant", "content": target_json_str},
    ]


def render_chat_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
) -> str:
    """Render messages with the tokenizer's chat template (disabling thinking mode if supported)."""
    if getattr(tokenizer, "chat_template", None):
        sig = inspect.signature(tokenizer.apply_chat_template)
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
        }
        if "enable_thinking" in sig.parameters:
            kwargs["enable_thinking"] = False
        return str(tokenizer.apply_chat_template(messages, **kwargs))

    parts = [f"{m['role'].upper()}: {m['content']}" for m in messages]
    if add_generation_prompt:
        parts.append("ASSISTANT:")
    return "\n".join(parts)
