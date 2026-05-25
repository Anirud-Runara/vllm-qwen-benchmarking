"""
Shared streaming request helpers for OpenAI-compatible chat/completions APIs.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Optional

import httpx


@dataclass
class RequestRecord:
    context_label: str
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    total_latency_ms: float
    tps: float
    error: Optional[str] = None
    concurrency_level: Optional[int] = None
    scenario: str = ""


def _build_messages(prompt: str, system_prompt: str = "") -> list[dict]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def _parse_stream_lines(
    lines_iter,
    t_start: float,
) -> tuple[int, int, float]:
    """
    Parse SSE lines from a sync iterator.
    Returns (prompt_tokens, completion_tokens, ttft_ms).
    TTFT is captured at the exact moment the first content token arrives.

    ``stream_options: {include_usage: true}`` causes vLLM to emit a final
    chunk containing the full usage object (prompt_tokens, completion_tokens).
    """
    prompt_tokens = 0
    completion_tokens = 0
    ttft_ms: Optional[float] = None

    for raw_line in lines_iter:
        line = raw_line.strip() if isinstance(raw_line, str) else raw_line.decode().strip()
        if not line or not line.startswith("data:"):
            continue
        chunk = line[len("data:"):].strip()
        if chunk == "[DONE]":
            break
        try:
            data = json.loads(chunk)
        except Exception:
            continue

        # choices may be [] on the usage-only final chunk sent when
        # stream_options.include_usage is true — guard against IndexError.
        choices = data.get("choices") or []
        delta = choices[0].get("delta", {}) if choices else {}
        content = delta.get("content", "")
        if content and ttft_ms is None:
            ttft_ms = (time.perf_counter() - t_start) * 1000

        usage = data.get("usage")
        if usage:
            prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
            completion_tokens = usage.get("completion_tokens", completion_tokens)
        elif content:
            completion_tokens += 1

    return prompt_tokens, completion_tokens, ttft_ms or 0.0


def stream_request(
    client: httpx.Client,
    base_url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    system_prompt: str = "",
) -> RequestRecord:
    """Synchronous streaming chat completion request."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model_name,
        "messages": _build_messages(prompt, system_prompt),
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    error_msg: Optional[str] = None
    t_start = time.perf_counter()
    prompt_tokens = 0
    completion_tokens = 0
    ttft_ms = 0.0

    try:
        with client.stream("POST", url, json=payload, timeout=timeout) as resp:
            resp.raise_for_status()
            prompt_tokens, completion_tokens, ttft_ms = _parse_stream_lines(
                resp.iter_lines(), t_start
            )
    except httpx.HTTPStatusError as exc:
        error_msg = f"HTTP {exc.response.status_code}"
    except Exception as exc:
        error_msg = str(exc)

    total_ms = (time.perf_counter() - t_start) * 1000
    if ttft_ms <= 0:
        ttft_ms = total_ms

    tps = (
        (completion_tokens / (total_ms / 1000))
        if total_ms > 0 and completion_tokens > 0
        else 0.0
    )

    return RequestRecord(
        context_label="",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_ms=ttft_ms,
        total_latency_ms=total_ms,
        tps=tps,
        error=error_msg,
    )


async def stream_request_async(
    client: httpx.AsyncClient,
    base_url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    system_prompt: str = "",
) -> RequestRecord:
    """
    Async streaming chat completion request.

    TTFT is captured inline during streaming (not after all chunks are
    buffered), which gives a true time-to-first-token measurement.
    ``stream_options: {include_usage: true}`` ensures the final chunk
    carries accurate prompt_tokens and completion_tokens.
    """
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model_name,
        "messages": _build_messages(prompt, system_prompt),
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    error_msg: Optional[str] = None
    t_start = time.perf_counter()
    prompt_tokens = 0
    completion_tokens = 0
    ttft_ms: Optional[float] = None

    try:
        async with client.stream("POST", url, json=payload, timeout=timeout) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                chunk = line[len("data:"):].strip()
                if chunk == "[DONE]":
                    break
                try:
                    data = json.loads(chunk)
                except Exception:
                    continue

                # Guard against choices=[] on the usage-only final chunk.
                choices = data.get("choices") or []
                delta = choices[0].get("delta", {}) if choices else {}
                content = delta.get("content", "")
                if content and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t_start) * 1000

                usage = data.get("usage")
                if usage:
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                    completion_tokens = usage.get("completion_tokens", completion_tokens)
                elif content:
                    completion_tokens += 1

    except httpx.HTTPStatusError as exc:
        error_msg = f"HTTP {exc.response.status_code}"
    except Exception as exc:
        error_msg = str(exc)

    total_ms = (time.perf_counter() - t_start) * 1000
    resolved_ttft = ttft_ms if ttft_ms is not None and ttft_ms > 0 else total_ms

    tps = (
        (completion_tokens / (total_ms / 1000))
        if total_ms > 0 and completion_tokens > 0
        else 0.0
    )

    return RequestRecord(
        context_label="",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_ms=resolved_ttft,
        total_latency_ms=total_ms,
        tps=tps,
        error=error_msg,
    )
