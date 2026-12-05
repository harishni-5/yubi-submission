"""Provider-agnostic LLM client (free tiers) with a guaranteed offline path.

The LLM is *never* on the valuation path: numbers come from the engine. The
LLM only (a) parses unstructured text into structured inputs, which are then
validated by deterministic code, and (b) phrases engine output in plain
language, which is then checked by the numeric grounding verifier.

Supported (first one with a key wins, or force with TRUEMARK_LLM_PROVIDER):
  groq        GROQ_API_KEY          (free tier, gpt-oss-120b / Qwen / Llama)
  gemini      GEMINI_API_KEY        (free tier, Gemini Flash-Lite)
  openrouter  OPENROUTER_API_KEY    (free ":free" models)
  ollama      OLLAMA_HOST           (local, no key)
Without any, every AI feature falls back to deterministic rule-based logic,
so the one-command run and the test-suite never need network access.
"""
from __future__ import annotations

import json
import os
import re
import time

import httpx


class LLMUnavailable(RuntimeError):
    pass


# Preferred models, best first. Hosted model names get retired often, so if the
# configured model 404s the client lists the provider's models and picks the
# first available preference (or any chat model) - no code change needed.
PREFERRED = {
    "groq": ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile"],
    "gemini": ["gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-flash-latest", "gemini-2.5-flash"],
    "openrouter": ["meta-llama/llama-3.3-70b-instruct:free"],
    "ollama": ["llama3.1"],
}
_KEYS = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY",
         "ollama": "OLLAMA_HOST"}
_NOT_CHAT = ("whisper", "tts", "guard", "orpheus", "image", "embed", "lyria", "transcribe", "robotics",
             "computer-use", "deep-research", "antigravity", "allam", "banana", "safeguard")


class LLMClient:
    """Primary provider + automatic failover to any other configured provider."""

    def __init__(self, provider: str | None = None, timeout: float = 30.0):
        self.timeout = timeout
        forced = (provider or os.getenv("TRUEMARK_LLM_PROVIDER", "")).lower().strip()
        order = [forced] if forced else ["groq", "gemini", "openrouter", "ollama"]
        self.chain = []                      # [(provider, model)]
        if forced != "offline":
            for p in order:
                if p in _KEYS and os.getenv(_KEYS[p]):
                    model = os.getenv("TRUEMARK_LLM_MODEL") if (forced and p == forced) else None
                    self.chain.append([p, model or PREFERRED[p][0]])
        self.last_latency_ms = None
        self.calls = 0
        self.failures = 0
        self.failovers = 0
        self.last_error = None
        self._discovered = set()

    @property
    def available(self) -> bool:
        return bool(self.chain)

    @property
    def provider(self):
        return self.chain[0][0] if self.chain else None

    @property
    def model(self):
        return self.chain[0][1] if self.chain else None

    def status(self) -> dict:
        return {"provider": self.provider or "offline (rule-based)", "model": self.model,
                "available": self.available, "failover_chain": [f"{p}:{m}" for p, m in self.chain],
                "calls": self.calls, "failures": self.failures, "failovers": self.failovers,
                "last_latency_ms": self.last_latency_ms, "last_error": self.last_error}

    # ------------------------------------------------------------------
    def _list_models(self, provider: str) -> list:
        if provider in ("groq", "openrouter"):
            url = ("https://api.groq.com/openai/v1/models" if provider == "groq"
                   else "https://openrouter.ai/api/v1/models")
            r = httpx.get(url, headers={"Authorization": f"Bearer {os.getenv(_KEYS[provider])}"}, timeout=self.timeout)
            r.raise_for_status()
            return [m["id"] for m in r.json().get("data", [])]
        if provider == "gemini":
            r = httpx.get("https://generativelanguage.googleapis.com/v1beta/models",
                          headers={"x-goog-api-key": os.getenv("GEMINI_API_KEY", "")}, timeout=self.timeout)
            r.raise_for_status()
            return [m["name"].split("/", 1)[-1] for m in r.json().get("models", [])
                    if "generateContent" in m.get("supportedGenerationMethods", [])]
        return []

    def _discover(self, entry: list) -> bool:
        p = entry[0]
        if p in self._discovered:
            return False
        self._discovered.add(p)
        try:
            avail = self._list_models(p)
        except Exception:
            return False
        for m in PREFERRED.get(p, []):
            if m in avail and m != entry[1]:
                entry[1] = m
                return True
        chat = [m for m in avail if not any(x in m.lower() for x in _NOT_CHAT) and m != entry[1]]
        if chat:
            entry[1] = sorted(chat)[0]
            return True
        return False

    def _request(self, provider, model, system, user, json_mode, temperature) -> str:
        if provider in ("groq", "openrouter"):
            url = ("https://api.groq.com/openai/v1/chat/completions" if provider == "groq"
                   else "https://openrouter.ai/api/v1/chat/completions")
            body = {"model": model, "temperature": temperature,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            r = httpx.post(url, json=body, headers={"Authorization": f"Bearer {os.getenv(_KEYS[provider])}"},
                           timeout=self.timeout)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        if provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            body = {"systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}],
                    "generationConfig": {"temperature": temperature}}
            if json_mode:
                body["generationConfig"]["responseMimeType"] = "application/json"
            r = httpx.post(url, json=body, headers={"x-goog-api-key": os.getenv("GEMINI_API_KEY", "")},
                           timeout=self.timeout)
            r.raise_for_status()
            parts = r.json()["candidates"][0]["content"]["parts"]
            return "".join(pt.get("text", "") for pt in parts if not pt.get("thought"))
        url = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/") + "/api/chat"
        body = {"model": model, "stream": False, "options": {"temperature": temperature},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            body["format"] = "json"
        r = httpx.post(url, json=body, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["message"]["content"]

    def chat(self, system: str, user: str, json_mode: bool = False, temperature: float = 0.1) -> str:
        if not self.available:
            raise LLMUnavailable("no LLM provider configured")
        t0 = time.perf_counter()
        self.calls += 1
        errors = []
        try:
            for k, entry in enumerate(self.chain):
                for _attempt in range(2):
                    try:
                        text = self._request(entry[0], entry[1], system, user, json_mode, temperature)
                        if not text or not text.strip():
                            raise ValueError("empty completion")
                        if k > 0:
                            self.failovers += 1
                        self.last_error = None
                        return text
                    except httpx.HTTPStatusError as e:
                        code = e.response.status_code
                        errors.append(f"{entry[0]}:{entry[1]} HTTP {code}")
                        # retired / unknown model -> discover a live one and retry once
                        if code in (400, 404) and self._discover(entry):
                            continue
                        break
                    except Exception as e:  # network, timeout, schema
                        errors.append(f"{entry[0]}:{entry[1]} {type(e).__name__}")
                        break
            self.failures += 1
            self.last_error = "; ".join(errors)[:300]
            raise LLMUnavailable(self.last_error)
        finally:
            self.last_latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    def chat_json(self, system: str, user: str) -> dict:
        text = self.chat(system, user, json_mode=True)
        return parse_json_loose(text)


def parse_json_loose(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("no JSON object in LLM output")
    return json.loads(text[start:end + 1])
