"""
Thin, dependency-light LLM clients. Every client returns an LLMResult with
the answer text and, where the API exposes them, token log-probabilities.

Spec strings:  "<provider>:<model>"
    openai:gpt-4o-mini            env OPENAI_API_KEY      (logprobs supported)
    groq:llama-3.1-8b-instant     env GROQ_API_KEY        (free tier, OpenAI-compatible)
    ollama:llama3.1:8b            local, no key           (http://localhost:11434)
    gemini:gemini-1.5-flash       env GEMINI_API_KEY
    anthropic:claude-3-5-haiku-latest  env ANTHROPIC_API_KEY
    together:meta-llama/Llama-3-8b-chat-hf  env TOGETHER_API_KEY
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import requests


@dataclass
class LLMResult:
    text: str
    model: str
    token_logprobs: list[float] = field(default_factory=list)
    raw: dict | None = None
    latency_s: float = 0.0


class _Base:
    def __init__(self, model: str):
        self.model = model

    def _post(self, url, headers, payload, retries=4):
        for i in range(retries):
            r = requests.post(url, headers=headers, json=payload, timeout=120)
            if r.status_code in (429, 500, 502, 503, 529):
                time.sleep(2 ** i * 2)
                continue
            r.raise_for_status()
            return r.json()
        r.raise_for_status()


class OpenAICompatible(_Base):
    BASES = {"openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
             "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
             "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
             "ollama": (os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/v1", None)}

    def __init__(self, provider, model):
        super().__init__(model)
        self.base, env = self.BASES[provider]
        self.key = os.environ.get(env, "") if env else "ollama"
        self.provider = provider

    def generate(self, prompt, system=None, temperature=0.0, max_tokens=512, logprobs=True) -> LLMResult:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        payload = {"model": self.model, "messages": msgs, "temperature": temperature, "max_tokens": max_tokens}
        if logprobs and self.provider in ("openai", "together", "ollama"):
            payload["logprobs"] = True
        t = time.time()
        j = self._post(f"{self.base}/chat/completions", {"Authorization": f"Bearer {self.key}"}, payload)
        ch = j["choices"][0]
        lps = []
        if ch.get("logprobs") and ch["logprobs"].get("content"):
            lps = [tok["logprob"] for tok in ch["logprobs"]["content"]]
        return LLMResult(ch["message"]["content"] or "", self.model, lps, j, time.time() - t)


class Anthropic(_Base):
    def generate(self, prompt, system=None, temperature=0.0, max_tokens=512, logprobs=False) -> LLMResult:
        payload = {"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                   "messages": [{"role": "user", "content": prompt}]}
        if system:
            payload["system"] = system
        t = time.time()
        j = self._post("https://api.anthropic.com/v1/messages",
                       {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}, payload)
        text = "".join(b.get("text", "") for b in j["content"])
        return LLMResult(text, self.model, [], j, time.time() - t)


class Gemini(_Base):
    def generate(self, prompt, system=None, temperature=0.0, max_tokens=512, logprobs=False) -> LLMResult:
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
               f"?key={os.environ['GEMINI_API_KEY']}")
        payload = {"contents": [{"parts": [{"text": (system + "\n\n" if system else "") + prompt}]}],
                   "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}}
        t = time.time()
        j = self._post(url, {}, payload)
        try:
            text = j["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError):
            text = ""
        return LLMResult(text, self.model, [], j, time.time() - t)


def get_client(spec: str):
    provider, model = spec.split(":", 1)
    if provider in OpenAICompatible.BASES:
        return OpenAICompatible(provider, model)
    if provider == "anthropic":
        return Anthropic(model)
    if provider == "gemini":
        return Gemini(model)
    raise ValueError(f"unknown provider {provider}")
