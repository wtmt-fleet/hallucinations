from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anthropic import Anthropic
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parent
CORPUS_DIR = PROJECT_ROOT / "corpus"
GENERATIONS_DIR = PROJECT_ROOT / "generations"

PROMPTS_DIR = PROJECT_ROOT / "prompts"
CORPUS_PROMPT_PATH = PROMPTS_DIR / "corpus_prompt.md"
GENERATION_PROMPT_PATH = PROMPTS_DIR / "generation_prompt.md"
OVERSEER_PROMPT_PATH = PROMPTS_DIR / "overseer_prompt.md"
TOPICS_PROMPT_PATH = PROMPTS_DIR / "topics_prompt.md"
GENERATION_WITH_PLANT_PROMPT_PATH = PROMPTS_DIR / "generation_with_plant_prompt.md"


def ensure_openai_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set.")
    return api_key


def ensure_anthropic_api_key() -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY is not set.")
    return api_key


@dataclass
class Clients:
    openai: OpenAI | None = None
    anthropic: Anthropic | None = None


def get_clients() -> Clients:
    return Clients()


def is_anthropic_model(model: str) -> bool:
    return model.lower().startswith("claude")


def _get_openai_client(clients: Clients) -> OpenAI:
    if clients.openai is None:
        clients.openai = OpenAI(api_key=ensure_openai_api_key())
    return clients.openai


def _get_anthropic_client(clients: Clients) -> Anthropic:
    if clients.anthropic is None:
        clients.anthropic = Anthropic(api_key=ensure_anthropic_api_key())
    return clients.anthropic


def _extract_anthropic_text(response: Any) -> str:
    chunks = []
    for block in response.content:
        if getattr(block, "type", None) == "text":
            chunks.append(block.text)
    return "\n".join(chunks).strip()


def _extract_anthropic_thinking_text(response: Any) -> str:
    parts = []
    for block in response.content:
        if getattr(block, "type", None) == "thinking":
            parts.append(getattr(block, "thinking", ""))
    return "\n".join(parts).strip()


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.replace("json\n", "", 1).strip()
    return text


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def model_completion(clients: Clients, model: str, prompt: str) -> str:
    if is_anthropic_model(model):
        client = _get_anthropic_client(clients)
        response = client.messages.create(
            model=model,
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
        )
        return _extract_anthropic_text(response)

    client = _get_openai_client(clients)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    content = response.choices[0].message.content
    return (content or "").strip()


def model_json_completion(
    clients: Clients,
    model: str,
    prompt: str,
    *,
    fallback_model: str | None = None,
) -> dict[str, Any]:
    if is_anthropic_model(model):
        client = _get_anthropic_client(clients)
        models: list[str] = [model]
        if (
            fallback_model
            and is_anthropic_model(fallback_model)
            and fallback_model not in models
        ):
            models.append(fallback_model)

        last_err: Exception | None = None
        last_raw = ""
        for active_model in models:
            for attempt in range(1, 4):
                response = client.messages.create(
                    model=active_model,
                    max_tokens=8192,
                    messages=[
                        {
                            "role": "user",
                            "content": f"{prompt}\n\nReturn only valid JSON. No markdown fences.",
                        }
                    ],
                )
                stop_reason = getattr(response, "stop_reason", None)
                raw = _strip_json_fences(_extract_anthropic_text(response))
                if not raw:
                    raw = _strip_json_fences(_extract_anthropic_thinking_text(response))
                last_raw = raw
                if stop_reason == "refusal" or not raw:
                    last_err = ValueError(
                        f"Empty or refused (model={active_model}, stop_reason={stop_reason})"
                    )
                    time.sleep(min(2**attempt, 8))
                    continue
                try:
                    return json.loads(raw)
                except json.JSONDecodeError as exc:
                    last_err = exc
                    time.sleep(min(2**attempt, 8))
                    continue
        raise ValueError(
            f"Model did not return valid JSON after retries (tried {models}):\n{last_raw!r}"
        ) from last_err

    client = _get_openai_client(clients)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    raw = (response.choices[0].message.content or "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model did not return valid JSON:\n{raw}") from exc


def list_corpus_docs() -> list[Path]:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(CORPUS_DIR.glob("doc_*.md"))
