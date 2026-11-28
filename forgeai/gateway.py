"""ForgeAI — Ollama LLM Gateway.

Single interface for all LLM calls in the factory and runtime.
Handles structured JSON output with bounded retries, connection errors,
and stderr logging.
"""

import json
import os
import re
import sys
from typing import Optional

import requests

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen3:4b"
DEFAULT_JUDGE_MODEL = "gemma3:4b"


def get_ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST).strip().rstrip("/")


def get_default_model() -> str:
    return os.environ.get("FORGEAI_MODEL", DEFAULT_MODEL)


def get_judge_model() -> str:
    return os.environ.get("FORGEAI_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)


def get_default_timeout() -> int:
    try:
        return int(os.environ.get("FORGEAI_TIMEOUT", "180"))
    except ValueError:
        return 180


def _strip_think_tags(text: str) -> str:
    """Remove any <think>...</think> or stray pre-</think> reasoning from model output."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned.strip()


def _strip_json_fences(text: str) -> str:
    """Remove markdown code fences and extract JSON object/array if wrapped."""
    cleaned = _strip_think_tags(text)
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def _extract_json_fallback(text: str) -> Optional[dict]:
    """Attempt to extract the first valid JSON object from noisy text."""
    cleaned = _strip_json_fences(text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        return {"data": parsed}
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def call_llm(
    prompt: str,
    system: str = "",
    model: Optional[str] = None,
    temperature: float = 0.0,
    json_mode: bool = False,
    timeout: Optional[int] = None,
) -> str:
    """Call Ollama chat API. Returns the assistant's response text."""
    target_model = model or get_default_model()
    effective_timeout = timeout if timeout is not None else get_default_timeout()
    host = get_ollama_host()
    url = f"{host}/api/chat"

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": target_model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": temperature,
            "repeat_penalty": 1.15,
            "num_predict": 2048,
        },
    }
    if json_mode:
        payload["format"] = "json"
    # Disable hidden thinking chain on qwen3 models so JSON/CPU responses don't stall
    if "qwen3" in target_model.lower() and os.environ.get("FORGEAI_THINK", "false").lower() != "true":
        payload["think"] = False

    try:
        resp = requests.post(url, json=payload, timeout=effective_timeout, stream=True)
    except requests.ConnectionError as exc:
        msg = (
            f"Cannot connect to Ollama at {host}. "
            "Ensure Ollama is running (`ollama serve`)."
        )
        print(f"[GATEWAY] model={target_model} status=connection_error", file=sys.stderr)
        raise ConnectionError(msg) from exc
    except requests.Timeout as exc:
        print(f"[GATEWAY] model={target_model} status=timeout", file=sys.stderr)
        raise TimeoutError(f"Ollama request timed out after {effective_timeout}s") from exc
    except requests.RequestException as exc:
        print(f"[GATEWAY] model={target_model} status=request_error", file=sys.stderr)
        raise RuntimeError(f"Ollama request failed: {exc}") from exc

    if resp.status_code == 404:
        print(f"[GATEWAY] model={target_model} status=model_not_found", file=sys.stderr)
        raise RuntimeError(
            f"Model '{target_model}' not found in Ollama. "
            f"Pull it with: ollama pull {target_model}"
        )

    if resp.status_code >= 400:
        print(
            f"[GATEWAY] model={target_model} status=http_{resp.status_code}",
            file=sys.stderr,
        )
        raise RuntimeError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}")

    parts = []
    eval_count = 0
    prompt_eval_count = 0
    try:
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            chunk = json.loads(raw_line)
            if "error" in chunk:
                raise RuntimeError(f"Ollama stream error: {chunk['error']}")
            msg_content = chunk.get("message", {}).get("content", "")
            if msg_content:
                parts.append(msg_content)
            if chunk.get("done"):
                eval_count = chunk.get("eval_count", 0) or 0
                prompt_eval_count = chunk.get("prompt_eval_count", 0) or 0
    except ValueError as exc:
        print(f"[GATEWAY] model={target_model} status=invalid_http_json", file=sys.stderr)
        raise RuntimeError("Ollama returned invalid JSON stream") from exc
    except requests.Timeout as exc:
        print(f"[GATEWAY] model={target_model} status=timeout", file=sys.stderr)
        raise TimeoutError(f"Ollama stream timed out after {effective_timeout}s") from exc
    except requests.RequestException as exc:
        print(f"[GATEWAY] model={target_model} status=request_error", file=sys.stderr)
        raise RuntimeError(f"Ollama stream failed: {exc}") from exc

    content = _strip_think_tags("".join(parts))
    total_tokens = eval_count + prompt_eval_count
    print(
        f"[GATEWAY] model={target_model} tokens={total_tokens} status=ok",
        file=sys.stderr,
    )
    return content


def call_llm_json(
    prompt: str,
    system: str = "",
    model: Optional[str] = None,
    temperature: float = 0.0,
    max_retries: int = 2,
) -> dict:
    """Call Ollama in JSON mode, parse response, retry up to max_retries on parse failure."""
    current_prompt = prompt
    last_raw = ""
    last_error = ""

    for attempt in range(max_retries + 1):
        # Bump temperature slightly on retries to escape greedy repeat-token loops
        attempt_temp = temperature if attempt == 0 else max(temperature, 0.25)
        try:
            raw = call_llm(
                prompt=current_prompt,
                system=system,
                model=model,
                temperature=attempt_temp,
                json_mode=True,
            )
            last_raw = raw
        except (ConnectionError, TimeoutError) as exc:
            # Fail fast on network/timeout errors instead of burning 3x timeout
            last_error = str(exc)
            print(
                f"[GATEWAY] json_attempt={attempt + 1} fatal_error={last_error}",
                file=sys.stderr,
            )
            return {"error": last_error, "raw": last_raw}
        except Exception as exc:
            last_error = str(exc)
            print(
                f"[GATEWAY] json_attempt={attempt + 1} error={last_error}",
                file=sys.stderr,
            )
            if attempt < max_retries:
                continue
            return {"error": last_error, "raw": last_raw}

        parsed = _extract_json_fallback(raw)
        if parsed is not None:
            return parsed

        last_error = "Response was not valid JSON"
        print(
            f"[GATEWAY] json_parse_failed attempt={attempt + 1}",
            file=sys.stderr,
        )
        current_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANT: Your previous response could not be parsed as valid JSON "
            f"({last_error}). Respond ONLY with a valid JSON object, no markdown or extra text."
        )

    return {
        "error": f"Failed to parse LLM response after {max_retries + 1} attempts",
        "raw": last_raw,
    }
