"""ForgeAI — Ollama LLM Gateway.

Single interface for all LLM calls in the factory and runtime.
Handles structured JSON output with bounded retries, connection errors,
and stderr logging.
"""

import json
import os
import re
import sys
import time
from typing import Optional

import requests

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen3:4b"
DEFAULT_JUDGE_MODEL = "gemma3:4b"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GEMINI_JUDGE_MODEL = "gemma-4-26b-a4b-it"
GEMINI_FALLBACK_CHAIN = [
    "gemini-2.5-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash-lite",
]


def get_gemini_api_key() -> str:
    return (
        os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    ).strip()


def _use_gemini(model: Optional[str] = None) -> bool:
    provider = os.environ.get("FORGEAI_PROVIDER", "").strip().lower()
    if provider == "ollama":
        return False
    if provider == "gemini":
        return True
    if model and (model.startswith("gemini") or model.startswith("gemma-4")):
        return True
    return bool(get_gemini_api_key())


def get_ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST).strip().rstrip("/")


def get_default_model() -> str:
    env_model = os.environ.get("FORGEAI_MODEL", "").strip()
    if env_model:
        return env_model
    return DEFAULT_GEMINI_MODEL if _use_gemini() else DEFAULT_MODEL


def get_judge_model() -> str:
    env_model = os.environ.get("FORGEAI_JUDGE_MODEL", "").strip()
    if env_model:
        return env_model
    return DEFAULT_GEMINI_JUDGE_MODEL if _use_gemini() else DEFAULT_JUDGE_MODEL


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


def _trim_prompt(text: str, max_chars: int = 120000) -> str:
    """Safely trim oversized prompts while preserving head instructions and tail question."""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.70)
    tail = max_chars - head - 80
    return (
        text[:head]
        + "\n\n[... middle context trimmed to stay within model prompt budget ...]\n\n"
        + text[-tail:]
    )


def _call_gemini(
    prompt: str,
    system: str,
    target_model: str,
    temperature: float,
    json_mode: bool,
    effective_timeout: int,
) -> str:
    """Call Google Gemini REST API with multi-model fallback and backoff."""
    api_key = get_gemini_api_key()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Set GEMINI_API_KEY or switch FORGEAI_PROVIDER=ollama."
        )

    safe_prompt = _trim_prompt(prompt)
    model_id = target_model.removeprefix("models/")
    candidates_to_try = [model_id]
    for fb in GEMINI_FALLBACK_CHAIN:
        if fb not in candidates_to_try:
            candidates_to_try.append(fb)

    resp = None
    used_model = model_id
    last_exc: Optional[Exception] = None

    for idx, cand_model in enumerate(candidates_to_try):
        used_model = cand_model
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{cand_model}:generateContent?key={api_key}"
        )

        gen_config: dict = {
            "temperature": temperature,
            "maxOutputTokens": 4096,
        }
        if json_mode and "gemma" not in cand_model.lower():
            gen_config["responseMimeType"] = "application/json"

        payload: dict = {
            "contents": [{"role": "user", "parts": [{"text": safe_prompt}]}],
            "generationConfig": gen_config,
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        try:
            resp = requests.post(url, json=payload, timeout=effective_timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
            tag = "timeout" if isinstance(exc, requests.Timeout) else "connection_error"
            print(f"[GATEWAY] provider=gemini model={cand_model} status={tag}", file=sys.stderr)
            if idx < len(candidates_to_try) - 1:
                time.sleep(min(2.0, 0.75 * (idx + 1)))
                continue
            if isinstance(exc, requests.Timeout):
                raise TimeoutError(f"Gemini request timed out after {effective_timeout}s") from exc
            raise ConnectionError(f"Cannot connect to Gemini API: {exc}") from exc
        except requests.RequestException as exc:
            print(f"[GATEWAY] provider=gemini model={cand_model} status=request_error", file=sys.stderr)
            raise RuntimeError(f"Gemini request failed: {exc}") from exc

        if resp.status_code in (429, 500, 503, 504) and idx < len(candidates_to_try) - 1:
            print(
                f"[GATEWAY] provider=gemini model={cand_model} status=http_{resp.status_code} retrying_fallback",
                file=sys.stderr,
            )
            time.sleep(min(2.5, 0.8 * (idx + 1)))
            continue

        if resp.status_code < 400:
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates and idx < len(candidates_to_try) - 1:
                print(
                    f"[GATEWAY] provider=gemini model={cand_model} status=empty_candidates retrying_fallback",
                    file=sys.stderr,
                )
                continue
            break
        break

    if resp is None:
        raise RuntimeError(f"Gemini request failed: {last_exc}")
    if resp.status_code >= 400:
        print(f"[GATEWAY] provider=gemini model={used_model} status=http_{resp.status_code}", file=sys.stderr)
        raise RuntimeError(f"Gemini returned HTTP {resp.status_code}: {resp.text[:300]}")

    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {str(data)[:200]}")

    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    usage = data.get("usageMetadata") or {}
    total_tokens = usage.get("totalTokenCount", 0) or 0
    print(
        f"[GATEWAY] provider=gemini model={used_model} tokens={total_tokens} status=ok",
        file=sys.stderr,
    )
    return _strip_think_tags(text)


def call_llm(
    prompt: str,
    system: str = "",
    model: Optional[str] = None,
    temperature: float = 0.0,
    json_mode: bool = False,
    timeout: Optional[int] = None,
) -> str:
    """Call configured LLM backend (Gemini API or Ollama). Returns assistant text."""
    target_model = model or get_default_model()
    effective_timeout = timeout if timeout is not None else get_default_timeout()

    if _use_gemini(target_model):
        if ":" in target_model and not target_model.startswith(("gemini", "gemma-4")):
            target_model = DEFAULT_GEMINI_MODEL
        return _call_gemini(
            prompt=prompt,
            system=system,
            target_model=target_model,
            temperature=temperature,
            json_mode=json_mode,
            effective_timeout=effective_timeout,
        )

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
