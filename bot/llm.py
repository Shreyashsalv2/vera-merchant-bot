"""Groq chat client (OpenAI-compatible) with multi-key rotation.

Env:
    GROQ_API_KEYS   comma-separated keys (preferred), or
    GROQ_API_KEY    single key
    GROQ_MODELS     comma-separated fallback chain (default gpt-oss-120b, qwen3.8-27b, gpt-oss-20b)
    GROQ_MODEL      single model (legacy)
    LLM_TIMEOUT     per-call seconds (default 8)
    LLM_BUDGET_S    total seconds across all model/key attempts (default 6)
"""
from __future__ import annotations

import itertools
import json
import logging
import os
import re
import threading
import time
from typing import Optional

import httpx

log = logging.getLogger("vera.llm")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODELS = "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b"


def _load_keys() -> list:
    raw = os.getenv("GROQ_API_KEYS") or os.getenv("GROQ_API_KEY") or ""
    return [k.strip() for k in raw.split(",") if k.strip()]


class GroqClient:
    """Tries models in order (each Groq model has its own per-minute token budget);
    a model that returns 429 is cooled down until its reset time and skipped."""

    def __init__(self) -> None:
        self.keys = _load_keys()
        raw = os.getenv("GROQ_MODELS") or os.getenv("GROQ_MODEL") or DEFAULT_MODELS
        self.models = [m.strip() for m in raw.split(",") if m.strip()]
        self.model = self.models[0]
        self.timeout = float(os.getenv("LLM_TIMEOUT", "8"))          # per HTTP call
        self.budget_s = float(os.getenv("LLM_BUDGET_S", "6"))        # whole fallback walk
        self._cycle = itertools.cycle(range(len(self.keys))) if self.keys else None
        self._lock = threading.Lock()
        self._cooldown: dict = {}  # (model, key) -> unix time when usable again
        self._client = httpx.AsyncClient(timeout=self.timeout, headers={"User-Agent": "vera-bot/1.0"})

    @property
    def enabled(self) -> bool:
        return bool(self.keys)

    def _next_key(self) -> str:
        with self._lock:
            return self.keys[next(self._cycle)]

    @staticmethod
    def _body(model: str, system: str, user: str, max_tokens: int) -> dict:
        body = {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        if "gpt-oss" in model:  # reasoning model: keep thinking short, leave room for the answer
            body["reasoning_effort"] = "low"
            body["max_tokens"] = max_tokens + 350
        elif "qwen3" in model:
            body["reasoning_effort"] = "none"
        return body

    async def complete_json(self, system: str, user: str, max_tokens: int = 450,
                            budget_s: Optional[float] = None) -> Optional[dict]:
        """Returns parsed JSON dict, or None on any failure (caller falls back).

        budget_s bounds the WHOLE model/key walk, so a slow Groq can never push a
        response past the judge's latency budget.
        """
        if not self.enabled:
            return None
        deadline = time.monotonic() + (budget_s if budget_s is not None else self.budget_s)
        for model in self.models:
            for _ in range(len(self.keys)):
                remaining = deadline - time.monotonic()
                if remaining < 0.5:
                    log.warning("llm budget exhausted; falling back")
                    return None
                key = self._next_key()
                if self._cooldown.get((model, key), 0) > time.time():
                    continue
                try:
                    r = await self._client.post(GROQ_URL, json=self._body(model, system, user, max_tokens),
                                                headers={"Authorization": f"Bearer {key}"},
                                                timeout=min(self.timeout, remaining))
                    if r.status_code == 429:
                        wait = _reset_seconds(r.headers)
                        self._cooldown[(model, key)] = time.time() + wait
                        log.warning("groq 429 on %s key ...%s, cooling %.0fs", model, key[-4:], wait)
                        continue
                    if r.status_code >= 500:
                        log.warning("groq %s on %s", r.status_code, model)
                        continue
                    if r.status_code != 200:
                        log.warning("groq error %s on %s: %s", r.status_code, model, r.text[:200])
                        break  # bad request for this model; try next model
                    out = _parse_json(r.json()["choices"][0]["message"].get("content") or "")
                    if out is not None:
                        return out
                    break
                except Exception as e:  # timeout / network / parse
                    log.warning("groq call failed on %s: %s", model, e)
                    break
        return None


def _reset_seconds(headers) -> float:
    for h in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        v = headers.get(h)
        if not v:
            continue
        try:
            if v.endswith("ms"):
                return float(v[:-2]) / 1000
            total, num = 0.0, ""
            for ch in v:
                if ch.isdigit() or ch == ".":
                    num += ch
                elif ch in "hms" and num:
                    total += float(num) * {"h": 3600, "m": 60, "s": 1}[ch]
                    num = ""
            return total + (float(num) if num else 0) or 10.0
        except ValueError:
            continue
    return 20.0


def _parse_json(text: str) -> Optional[dict]:
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


llm = GroqClient()
