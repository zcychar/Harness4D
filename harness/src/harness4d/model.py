"""Thin vision-language model client protocol and OpenAI-compatible adapter."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any, Protocol, Sequence

from PIL import Image

from .config import ModelConfig


class CompletionClient(Protocol):
    def complete(self, system: str, messages: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]: ...


def text_part(text: str) -> dict[str, Any]:
    return {"kind": "text", "text": text}


def image_part(data_b64: str, media_type: str = "image/jpeg") -> dict[str, Any]:
    return {"kind": "image", "data": data_b64, "media_type": media_type}


def encode_image_file_part(img_path: Path, media_type: str = "image/jpeg", max_side: int = 1152) -> dict[str, Any]:
    """Read an image file, downscale if larger than `max_side`, and encode as base64."""
    raw = img_path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            scale = float(max_side) / float(max(w, h))
            im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        fmt = "PNG" if media_type == "image/png" else "JPEG"
        im.save(buf, format=fmt, quality=84)
        raw = buf.getvalue()
    return image_part(base64.b64encode(raw).decode("ascii"), media_type=media_type)


def _to_openai_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for msg in messages:
        content: list[dict[str, Any]] = []
        for part in msg["parts"]:
            if part["kind"] == "text":
                content.append({"type": "text", "text": part["text"]})
            elif part["kind"] == "image":
                mime = part.get("media_type", "image/jpeg")
                content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{part['data']}"}})
        payload.append({"role": msg["role"], "content": content})
    return payload


class OpenAICompatClient:
    """Adapter for any OpenAI-compatible multimodal chat-completions endpoint."""

    def __init__(self, config: ModelConfig) -> None:
        if not config.name:
            raise ValueError("Model name is required. Set `model.name` in YAML or `HARNESS4D_MODEL`.")
        api_key = os.environ.get(config.api_key_env, "")
        if not api_key:
            raise ValueError(f"Missing API key in environment variable `{config.api_key_env}`.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the `openai` extra: `pip install -e './harness[openai]'`.") from exc

        self._config = config
        self._client = OpenAI(api_key=api_key, base_url=config.base_url or None)

    def complete(self, system: str, messages: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        resp = self._client.chat.completions.create(
            model=self._config.name,
            messages=_to_openai_messages(system, messages),
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
        )
        text = resp.choices[0].message.content or ""
        usage_obj = resp.usage
        usage = {
            "input_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
            "output_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
            "cost": 0.0,
        }
        return text, usage


class MockClient:
    """Deterministic scripted client for offline tests and smoke runs."""

    def __init__(self, replies: Sequence[str]) -> None:
        self._replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def complete(self, system: str, messages: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        idx = len(self.calls)
        self.calls.append({"system": system, "num_messages": len(messages)})
        reply = self._replies[idx] if idx < len(self._replies) else "DONE"
        return reply, {"input_tokens": 0, "output_tokens": 0, "cost": 0.0}
