"""llm_client.py - one client for Gemini, Groq and (optional) OpenAI.

Gemini and Groq are called through the *openai* SDK (their OpenAI-compatible endpoints).
Gemini JSON mode with a schema uses the native google-genai SDK (response_mime_type +
response_schema), as the brief asks.

Every call is appended to calls_log.csv. Keys are only read from .env and never printed.
"""
import base64
import csv
import io
import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

import schemas

load_dotenv()

LOG_FILE = Path("calls_log.csv")
LOG_COLUMNS = ["timestamp", "tool", "provider", "model", "prompt_tokens", "completion_tokens",
               "total_tokens", "latency_s", "ttft_s", "success", "retries", "valid_json",
               "est_cost_usd", "error_kind", "error"]

PROVIDERS = {
    "gemini": dict(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                   key_env="GEMINI_API_KEY", model_env="GEMINI_MODEL",
                   vision_env="GEMINI_VISION_MODEL", default_model="gemini-flash-latest"),
    "groq": dict(base_url="https://api.groq.com/openai/v1",
                 key_env="GROQ_API_KEY", model_env="GROQ_MODEL",
                 vision_env="GROQ_VISION_MODEL", default_model="openai/gpt-oss-20b",
                 default_vision="meta-llama/llama-4-scout-17b-16e-instruct"),
    "openai": dict(base_url=None, key_env="OPENAI_API_KEY", model_env="OPENAI_MODEL",
                   vision_env="OPENAI_VISION_MODEL", default_model="gpt-4o-mini"),
}


# =============================================================== config helpers
def available_providers() -> List[str]:
    """Providers whose key is present in .env (never returns the key itself)."""
    return [p for p, c in PROVIDERS.items() if os.getenv(c["key_env"])]


def get_model(provider: str, vision: bool = False) -> str:
    c = PROVIDERS[provider]
    if vision:
        return os.getenv(c["vision_env"]) or c.get("default_vision") or os.getenv(c["model_env"]) or c["default_model"]
    return os.getenv(c["model_env"]) or c["default_model"]


def _client(provider: str):
    from openai import OpenAI
    c = PROVIDERS[provider]
    key = os.getenv(c["key_env"])
    if not key:
        raise PermissionError(f"{c['key_env']} is missing. Add it to your .env file.")
    # max_retries=0: WE do retries so we can count them in the log
    return OpenAI(api_key=key, base_url=c["base_url"], timeout=90, max_retries=0)


def load_pricing() -> dict:
    try:
        return json.loads(Path("pricing.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def estimate_cost(provider, prompt_tokens, completion_tokens) -> Optional[float]:
    p = load_pricing().get(provider) or {}
    if p.get("input_per_1m") is None or p.get("output_per_1m") is None or prompt_tokens is None:
        return None
    return round((prompt_tokens * p["input_per_1m"] + (completion_tokens or 0) * p["output_per_1m"]) / 1e6, 6)


# ================================================================== tokens
def count_tokens_tiktoken(text: str) -> int:
    import tiktoken
    try:
        enc = tiktoken.get_encoding("o200k_base")
    except Exception:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


# ============================================================ error handling
def classify_error(e: Exception):
    """-> (kind, friendly message). kind in bad_key|rate_limit|network|bad_request|other"""
    s = f"{type(e).__name__}: {e}"
    low = s.lower()
    code = getattr(e, "status_code", None)
    if isinstance(e, PermissionError) or code in (401, 403) or "api key" in low and ("invalid" in low or "not valid" in low) \
            or "unauthenticated" in low or "api_key_invalid" in low:
        return "bad_key", "API key missing or invalid. Check your .env file (never share the key)."
    if code == 429 or "rate limit" in low or "resource_exhausted" in low or "quota" in low or "429" in low:
        return "rate_limit", "Rate limit or free quota reached. Wait a minute and try again, or switch provider."
    if "timeout" in low or "connection" in low or "network" in low:
        return "network", "Network problem or timeout. Check your internet and try again."
    if code == 400 or "bad request" in low or "invalid_argument" in low:
        return "bad_request", f"The provider rejected the request (wrong model ID or unsupported setting?): {str(e)[:300]}"
    return "other", f"Unexpected error: {str(e)[:300]}"


# ===================================================================== log
def log_call(**row):
    row.setdefault("timestamp", time.strftime("%Y-%m-%d %H:%M:%S"))
    new = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k) for k in LOG_COLUMNS})


@dataclass
class LLMResult:
    text: str = ""
    provider: str = ""
    model: str = ""
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    latency_s: Optional[float] = None
    ttft_s: Optional[float] = None
    retries: int = 0
    error: Optional[str] = None
    error_kind: Optional[str] = None
    friendly_error: Optional[str] = None
    est_cost_usd: Optional[float] = None

    @property
    def ok(self):
        return self.error is None

    @property
    def total_tokens(self):
        if self.prompt_tokens is None:
            return None
        return self.prompt_tokens + (self.completion_tokens or 0)


def _log_result(r: LLMResult, tool: str, valid_json=None):
    log_call(tool=tool, provider=r.provider, model=r.model, prompt_tokens=r.prompt_tokens,
             completion_tokens=r.completion_tokens, total_tokens=r.total_tokens,
             latency_s=r.latency_s, ttft_s=r.ttft_s, success=r.ok, retries=r.retries,
             valid_json=valid_json, est_cost_usd=r.est_cost_usd,
             error_kind=r.error_kind, error=(r.error or "")[:200])


# ============================================================== message utils
def image_message(text: str, images: List[bytes], mime: str = "image/png", role="user") -> dict:
    """OpenAI-style vision message: text + one or more images as base64 data URLs.
    The same format works for Gemini and Groq (Groq: max 5 images per request)."""
    content: List[Dict[str, Any]] = [{"type": "text", "text": text}]
    for b in images:
        b64 = base64.b64encode(b).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    return {"role": role, "content": content}


def trim_history(messages: List[dict], n_turns: int) -> List[dict]:
    """Keep system message(s) + the last n_turns user/assistant pairs."""
    system = [m for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]
    return system + rest[-2 * n_turns:]


def _messages_text(messages) -> str:
    out = []
    for m in messages:
        c = m["content"]
        out.append(c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if p.get("type") == "text"))
    return "\n".join(out)


# ===================================================== one raw (non-stream) call
def _gemini_native(messages, model, json_mode, schema, params):
    """Native google-genai call: used for Gemini JSON mode (+ optional response_schema)."""
    from google import genai
    from google.genai import types
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise PermissionError("GEMINI_API_KEY is missing. Add it to your .env file.")
    client = genai.Client(api_key=key)
    system, contents = [], []
    for m in messages:
        if m["role"] == "system":
            system.append(m["content"] if isinstance(m["content"], str) else _messages_text([m]))
            continue
        parts = []
        if isinstance(m["content"], str):
            parts.append(types.Part.from_text(text=m["content"]))
        else:
            for p in m["content"]:
                if p["type"] == "text":
                    parts.append(types.Part.from_text(text=p["text"]))
                elif p["type"] == "image_url":
                    header, b64 = p["image_url"]["url"].split(",", 1)
                    mime = header.split(";")[0].split(":")[1]
                    parts.append(types.Part.from_bytes(data=base64.b64decode(b64), mime_type=mime))
        contents.append(types.Content(role="user" if m["role"] == "user" else "model", parts=parts))
    cfg = {}
    if system:
        cfg["system_instruction"] = "\n".join(system)
    if params.get("temperature") is not None:
        cfg["temperature"] = params["temperature"]
    if params.get("max_tokens"):
        cfg["max_output_tokens"] = params["max_tokens"]
    if json_mode:
        cfg["response_mime_type"] = "application/json"
        if json_mode == "schema" and schema is not None:
            cfg["response_schema"] = schema
    resp = client.models.generate_content(model=model, contents=contents,
                                          config=types.GenerateContentConfig(**cfg))
    u = resp.usage_metadata
    return (resp.text or ""), (u.prompt_token_count if u else None), (u.candidates_token_count if u else None)


def _openai_call(provider, messages, model, json_mode, schema, params):
    client = _client(provider)
    kw = dict(model=model, messages=messages)
    kw.update({k: v for k, v in params.items() if v is not None})
    if json_mode == "json_object":
        kw["response_format"] = {"type": "json_object"}
    elif json_mode == "schema" and schema is not None:
        kw["response_format"] = {"type": "json_schema", "json_schema": {
            "name": schema.__name__, "strict": provider == "openai",
            "schema": schemas.strict_schema(schema.model_json_schema())}}
    r = client.chat.completions.create(**kw)
    u = r.usage
    return (r.choices[0].message.content or ""), (u.prompt_tokens if u else None), (u.completion_tokens if u else None)


# ================================================================== chat()
def chat(provider: str, messages: List[dict], stream: bool = False, model: Optional[str] = None,
         tool: str = "chat", json_mode: Optional[str] = None, schema: Optional[type] = None,
         max_retries: int = 2, log: bool = True, **params):
    """chat(provider, messages, stream=False, **params)

    params: temperature, max_tokens, ... (passed on to the provider; a rejected one comes back
    as a friendly error - that is a valid finding for your notebook).
    json_mode: None | 'json_object' | 'schema'  (schema = a Pydantic class)
    Returns an LLMResult (never raises). With stream=True returns a ChatStream you can
    iterate (or give to st.write_stream); call .result() afterwards for the stats.
    """
    model = model or get_model(provider)
    if stream:
        return ChatStream(provider, messages, model, tool, params, log)
    res = LLMResult(provider=provider, model=model)
    t_all = time.time()
    for attempt in range(max_retries + 1):
        try:
            if provider == "gemini" and json_mode:
                text, pt, ct = _gemini_native(messages, model, json_mode, schema, params)
            else:
                text, pt, ct = _openai_call(provider, messages, model, json_mode, schema, params)
            if pt is None:  # provider gave no usage -> estimate
                pt, ct = count_tokens_tiktoken(_messages_text(messages)), count_tokens_tiktoken(text)
            res.text, res.prompt_tokens, res.completion_tokens = text, pt, ct
            res.error = res.error_kind = res.friendly_error = None
            break
        except Exception as e:  # noqa
            res.error = f"{type(e).__name__}: {e}"[:500]
            res.error_kind, res.friendly_error = classify_error(e)
            if res.error_kind in ("rate_limit", "network") and attempt < max_retries:
                res.retries += 1
                time.sleep(2 * (2 ** attempt))
                continue
            break
    res.latency_s = round(time.time() - t_all, 3)
    res.est_cost_usd = estimate_cost(provider, res.prompt_tokens, res.completion_tokens)
    if log:
        _log_result(res, tool)
    return res


class ChatStream:
    """Iterable of text chunks. Measures time-to-first-token (ttft) and total time."""

    def __init__(self, provider, messages, model, tool, params, log=True):
        self.provider, self.messages, self.model, self.tool = provider, messages, model, tool
        self.params, self.log = params, log
        self._res = LLMResult(provider=provider, model=model)

    def __iter__(self):
        r = self._res
        t0, chunks, pt, ct = time.time(), [], None, None
        try:
            client = _client(self.provider)
            kw = dict(model=self.model, messages=self.messages, stream=True,
                      stream_options={"include_usage": True})
            kw.update({k: v for k, v in self.params.items() if v is not None})
            try:
                stream = client.chat.completions.create(**kw)
            except Exception as e:
                if "stream_options" not in str(e):
                    raise
                kw.pop("stream_options")
                stream = client.chat.completions.create(**kw)
            for chunk in stream:
                if getattr(chunk, "usage", None):
                    pt, ct = chunk.usage.prompt_tokens, chunk.usage.completion_tokens
                if chunk.choices and chunk.choices[0].delta.content:
                    if r.ttft_s is None:
                        r.ttft_s = round(time.time() - t0, 3)
                    piece = chunk.choices[0].delta.content
                    chunks.append(piece)
                    yield piece
        except Exception as e:  # noqa
            r.error = f"{type(e).__name__}: {e}"[:500]
            r.error_kind, r.friendly_error = classify_error(e)
        finally:
            r.latency_s = round(time.time() - t0, 3)
            r.text = "".join(chunks)
            if pt is None and r.error is None:
                pt, ct = count_tokens_tiktoken(_messages_text(self.messages)), count_tokens_tiktoken(r.text)
            r.prompt_tokens, r.completion_tokens = pt, ct
            r.est_cost_usd = estimate_cost(self.provider, pt, ct)
            if self.log:
                _log_result(r, self.tool + "_stream")

    def result(self) -> LLMResult:
        return self._res


# ======================================================== JSON + Pydantic retry
def extract_json(text: str):
    """json.loads with code-fence stripping and a fallback that finds the first {...} / [...]."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json|JSON)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", t, flags=re.S)
        if m:
            return json.loads(m.group(1))
        raise


@dataclass
class StructuredResult:
    obj: Optional[BaseModel] = None
    success: bool = False
    attempts: int = 0                      # 1, 2, 3 ... (or max_retries if it failed)
    errors: List[str] = field(default_factory=list)
    raw: List[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    last: Optional[LLMResult] = None       # last LLMResult (has friendly_error)

    @property
    def outcome(self) -> str:
        return f"attempt {self.attempts}" if self.success else "fail"


def get_structured(model_cls: type, messages: List[dict], provider: str = "groq", max_retries: int = 3,
                   mode: str = "json_object", context: Optional[dict] = None, tool: str = "structured",
                   chat_fn: Optional[Callable] = None, model: Optional[str] = None, **params) -> StructuredResult:
    """get_structured(model, messages, max_retries=3)

    Asks the model for JSON matching `model_cls`, validates with Pydantic and, if invalid,
    SENDS THE VALIDATION ERROR BACK to the model and tries again (up to max_retries attempts).

    mode: 'prompt' (only instructions) | 'json_object' (JSON mode) | 'schema' (response_schema)
    chat_fn: inject a fake chat function to test the loop without the network (see notebook Task 5).
    """
    chat_fn = chat_fn or chat
    schema_txt = json.dumps(model_cls.model_json_schema())
    instr = ("Respond with ONLY valid JSON (no markdown, no commentary) that matches this JSON schema:\n"
             + schema_txt)
    msgs = [{"role": "system", "content": instr}] + [dict(m) for m in messages]
    json_mode = None if mode == "prompt" else mode
    out = StructuredResult()
    for attempt in range(1, max_retries + 1):
        out.attempts = attempt
        r = chat_fn(provider, msgs, model=model, tool=tool, json_mode=json_mode,
                    schema=model_cls if mode == "schema" else None, log=False, **params)
        out.last = r
        out.prompt_tokens += r.prompt_tokens or 0
        out.completion_tokens += r.completion_tokens or 0
        out.latency_s += r.latency_s or 0
        if not r.ok:                                  # API problem, retrying the same call rarely helps
            out.errors.append(r.friendly_error or r.error)
            _log_result(r, tool, valid_json=False)
            return out
        out.raw.append(r.text)
        try:
            data = extract_json(r.text)
            obj = model_cls.model_validate(data, context=context)
            out.obj, out.success = obj, True
            r.retries = attempt - 1
            _log_result(r, tool, valid_json=True)
            return out
        except (json.JSONDecodeError, ValidationError, ValueError) as e:
            err = str(e)[:600]
            out.errors.append(err)
            r.retries = attempt - 1
            _log_result(r, tool, valid_json=False)
            msgs.append({"role": "assistant", "content": r.text})
            msgs.append({"role": "user", "content":
                         f"Your JSON was invalid: {err}\nFix the problems and reply with ONLY the corrected JSON."})
    return out


# ================================================================ image (Task 8)
def generate_image(prompt: str, steps: int = 4, retries: int = 3, tool: str = "image") -> dict:
    """Cloudflare Workers AI FLUX.1 schnell -> PNG/JPEG bytes. Retries with exponential backoff.
    Returns dict(image=bytes|None, error=str|None, retries=int, latency_s=float)."""
    token, acct = os.getenv("CLOUDFLARE_API_TOKEN"), os.getenv("CLOUDFLARE_ACCOUNT_ID")
    model = os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell")
    out = dict(image=None, error=None, retries=0, latency_s=None)
    if not token or not acct:
        out["error"] = "CLOUDFLARE_API_TOKEN / CLOUDFLARE_ACCOUNT_ID missing in .env"
        log_call(tool=tool, provider="cloudflare", model=model, success=False, retries=0,
                 error_kind="bad_key", error=out["error"])
        return out
    url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{model}"
    t0 = time.time()
    for attempt in range(retries + 1):
        kind = None
        try:
            r = requests.post(url, headers={"Authorization": f"Bearer {token}"},
                              json={"prompt": prompt, "steps": steps}, timeout=120)
            if r.status_code == 200:
                if r.headers.get("content-type", "").startswith("image/"):
                    out["image"] = r.content
                else:
                    data = r.json()
                    b64 = (data.get("result") or {}).get("image") or data.get("image")
                    if not b64:
                        raise ValueError(f"no image field in response: {str(data)[:200]}")
                    out["image"] = base64.b64decode(b64)
                out["error"] = None
                break
            kind = "bad_key" if r.status_code in (401, 403) else "rate_limit" if r.status_code == 429 else "other"
            out["error"] = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code in (401, 403):
                break  # retrying a bad key is pointless
        except Exception as e:  # noqa
            kind, out["error"] = "network", f"{type(e).__name__}: {e}"[:300]
        if attempt < retries:
            out["retries"] += 1
            time.sleep(2 * (2 ** attempt))   # backoff 2s, 4s, 8s
    out["latency_s"] = round(time.time() - t0, 3)
    log_call(tool=tool, provider="cloudflare", model=model, latency_s=out["latency_s"],
             success=out["image"] is not None, retries=out["retries"],
             error_kind=None if out["image"] else kind, error=(out["error"] or "")[:200])
    return out


def placeholder_image(text: str = "image failed", size=(768, 512)) -> bytes:
    """Grey placeholder PNG used when image generation fails."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", size, (225, 225, 225))
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, size[0] - 9, size[1] - 9], outline=(150, 150, 150), width=3)
    d.text((24, size[1] // 2 - 6), f"[placeholder] {text}"[:90], fill=(90, 90, 90))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ============================================================ vision (Task 9)
DETAIL_PROMPTS = {
    "short": "Describe this image in ONE sentence.",
    "medium": "Describe this image in 3-4 sentences: main subject, setting, colours, mood.",
    "detailed": "Describe this image in detail (about 120 words): objects, text, layout, colours, people, mood.",
    "alt_text": "Write alt text for this image for a blind user: max 125 characters, no 'image of'.",
}


def describe_image(provider: str, image: bytes, level: str = "medium", mime="image/png") -> LLMResult:
    msgs = [image_message(DETAIL_PROMPTS[level], [image], mime)]
    return chat(provider, msgs, model=get_model(provider, vision=True), tool=f"describe_{level}")
