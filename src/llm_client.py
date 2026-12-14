"""LLM Client kết nối OpenAI-compatible API (FIT-AI HCMUS / OpenRouter / OpenAI)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "Qwen-27B"
DEFAULT_FITAI_BASE_URL = "https://api-fit.hcmus.edu.vn/v1"

_PLACEHOLDER_KEYS = {
    "",
    "sk-your-fitai-api-key-here",
    "your-api-key-here",
    "your-local-api-key",
    "sk-or-v1-your-key-here",
    "sk-your-openai-key-here",
}


def load_env_file(env_path: Path | None = None) -> None:
    """Nạp biến môi trường từ .env (ưu tiên python-dotenv nếu có, fallback parser tích hợp)."""
    path = env_path or (Path(__file__).resolve().parent.parent / ".env")
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(path, override=False)
        return
    except ImportError:
        pass

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _clean_key(val: str | None) -> str | None:
    if not val:
        return None
    stripped = val.strip()
    return None if stripped in _PLACEHOLDER_KEYS else stripped


def strip_thinking_tags(text: str) -> str:
    """Loại bỏ block <think>...</think> nếu model reasoning sinh ra trước câu trả lời."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def resolve_real_config(
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[str | None, str, str]:
    """Xác định (base_url, api_key, model) tương thích cả chuẩn FIT-AI reference lẫn cấu hình chung."""
    load_env_file()

    resolved_model = (
        model
        or os.getenv("VIETJET_MODEL")
        or os.getenv("FITAI_MODEL")
        or os.getenv("LLM_MODEL")
        or os.getenv("KEYCRAFT_MODEL")
        or os.getenv("DEMO_MODEL")
        or DEFAULT_MODEL
    )

    if _clean_key(api_key):
        resolved_url = (
            base_url
            or os.getenv("FITAI_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or DEFAULT_FITAI_BASE_URL
        )
        return resolved_url, _clean_key(api_key) or "", resolved_model

    fitai_key = _clean_key(os.getenv("FITAI_API_KEY") or os.getenv("FIT_API_KEY"))
    if fitai_key:
        resolved_url = (
            base_url
            or os.getenv("FITAI_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or DEFAULT_FITAI_BASE_URL
        )
        return resolved_url, fitai_key, resolved_model

    llm_key = _clean_key(os.getenv("LLM_API_KEY"))
    if llm_key:
        resolved_url = (
            base_url
            or os.getenv("LLM_BASE_URL")
            or os.getenv("FITAI_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or DEFAULT_FITAI_BASE_URL
        )
        return resolved_url, llm_key, resolved_model

    openrouter_key = _clean_key(os.getenv("OPENROUTER_API_KEY"))
    if openrouter_key:
        resolved_url = (
            base_url
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or "https://openrouter.ai/api/v1"
        )
        return resolved_url, openrouter_key, resolved_model

    openai_key = _clean_key(os.getenv("OPENAI_API_KEY"))
    if openai_key:
        resolved_url = base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_BASE_URL")
        return resolved_url, openai_key, resolved_model

    raise RuntimeError(
        "Thiếu API key hợp lệ. Hãy sao chép .env.example thành .env "
        "và điền FITAI_API_KEY (hoặc OPENROUTER_API_KEY / OPENAI_API_KEY / LLM_API_KEY)."
    )


class OpenAICompatibleLLMClient:
    """Client kết nối FIT-AI HCMUS (Qwen-27B), OpenRouter, OpenAI hoặc Local vLLM/Ollama."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        from openai import OpenAI

        self.base_url, self.api_key, self.model = resolve_real_config(
            base_url=base_url,
            api_key=api_key,
            model=model,
        )
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    @property
    def mode_label(self) -> str:
        target = self.base_url or "https://api.openai.com/v1"
        return f"REAL ({self.model} @ {target})"

    def classify(
        self,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any] | None = None,
        **_: Any,
    ) -> str:
        from openai import BadRequestError

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
        }
        if json_schema is not None:
            try:
                resp = self.client.chat.completions.create(
                    **kwargs,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "intent_classification",
                            "schema": json_schema,
                        },
                    },
                )
                return strip_thinking_tags(resp.choices[0].message.content or "")
            except BadRequestError:
                # Fallback về prompt-only nếu endpoint không hỗ trợ response_format=json_schema
                pass

        resp = self.client.chat.completions.create(**kwargs)
        return strip_thinking_tags(resp.choices[0].message.content or "")

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
        }
        if tools:
            kwargs["tools"] = tools

        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        tool_calls: list[dict[str, Any]] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                raw_args = tc.function.arguments or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}
                if not isinstance(parsed_args, dict):
                    parsed_args = {}
                tool_calls.append(
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "args": parsed_args,
                    }
                )
        clean_content = strip_thinking_tags(msg.content) if msg.content else None
        return {"content": clean_content, "tool_calls": tool_calls}
