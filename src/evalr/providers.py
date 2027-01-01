"""Small synchronous provider interface. No hidden SDK retries or model defaults."""

import hashlib
import json
import os
import re
import time
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import httpx

from .models import Completion, Tokens


class ProviderError(RuntimeError):
    pass


class Client(Protocol):
    name: str
    model: str

    def complete(self, system: str, prompt: str) -> Completion: ...


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAICompatible:
    def __init__(
        self,
        name: str,
        model: str,
        base_url: str,
        api_key: str,
        prices: tuple[float, float] | None = None,
        timeout: float = 30,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name, self.model = name, model
        self.prices = prices
        self.http = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    def complete(self, system: str, prompt: str) -> Completion:
        start = time.perf_counter()
        response = self.http.post(
            "chat/completions",
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage") or {}
        known = "prompt_tokens" in usage and "completion_tokens" in usage
        tokens = Tokens(
            input=usage.get("prompt_tokens", 0),
            output=usage.get("completion_tokens", 0),
            known=known,
        )
        cost = None
        if known and self.prices is not None:
            cost = (tokens.input * self.prices[0] + tokens.output * self.prices[1]) / 1e6
        return Completion(
            content=body["choices"][0]["message"]["content"],
            provider=self.name,
            model=body.get("model", self.model),
            latency_ms=(time.perf_counter() - start) * 1000,
            tokens=tokens,
            cost_usd=cost,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.http.post("embeddings", json={"model": self.model, "input": texts})
        response.raise_for_status()
        rows = sorted(response.json()["data"], key=lambda row: row["index"])
        return [[float(x) for x in row["embedding"]] for row in rows]


class Groq(OpenAICompatible):
    def __init__(
        self,
        model: str,
        api_key: str,
        prices: tuple[float, float] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(
            "groq", model, "https://api.groq.com/openai/v1", api_key, prices, transport=transport
        )


class Router:
    """Retry transient failures, then try the next provider; preserve attempted latency."""

    def __init__(self, clients: Sequence[Client], retries: int = 2, backoff: float = 0.25) -> None:
        if not clients or retries < 0:
            raise ValueError("Need at least one client and nonnegative retries")
        self.clients = clients
        self.retries, self.backoff = retries, backoff
        self.name = " -> ".join(c.name for c in clients)
        self.model = " -> ".join(c.model for c in clients)

    def complete(self, system: str, prompt: str) -> Completion:
        start = time.perf_counter()
        attempts = 0
        failures: list[str] = []
        for client in self.clients:
            for attempt in range(self.retries + 1):
                attempts += 1
                try:
                    result = client.complete(system, prompt)
                    return result.model_copy(
                        update={
                            "attempts": attempts,
                            "latency_ms": (time.perf_counter() - start) * 1000,
                        }
                    )
                except (httpx.HTTPError, ProviderError, KeyError, ValueError, TypeError) as exc:
                    failures.append(f"{client.name}: {type(exc).__name__}")
                    transient = isinstance(exc, (httpx.TransportError, ProviderError))
                    if isinstance(exc, httpx.HTTPStatusError):
                        transient = exc.response.status_code in (408, 409, 429) or (
                            exc.response.status_code >= 500
                        )
                    if not transient or attempt == self.retries:
                        break
                    time.sleep(self.backoff * (2**attempt))
        raise ProviderError("; ".join(failures))


class DemoClient:
    """Deterministic offline fixture, explicitly not a production model or judge."""

    name = "offline-fixture"

    def __init__(self, model: str = "demo-good") -> None:
        self.model = model

    def complete(self, system: str, prompt: str) -> Completion:
        data = json.loads(prompt)
        if system.startswith("JUDGE"):
            answer = data["answer"]
            context = data["context"]
            grounded = answer.casefold() in context.casefold() or answer == "I don't know."
            content = json.dumps({"grounded": grounded, "reason": "Fixture substring rule"})
        else:
            content = data["context"].split("Answer: ", 1)[-1].split("\n", 1)[0]
            if self.model == "demo-bad" and data["id"] in {"faq-01", "faq-02", "faq-03", "faq-04"}:
                content = "Unsupported answer."
        return Completion(
            content=content,
            provider=self.name,
            model=self.model,
            latency_ms=1,
            tokens=Tokens(input=len(prompt.split()), output=len(content.split()), known=False),
            cost_usd=0,
        )


class HashEmbedder:
    """Offline token-hash vector fallback for smoke tests, not semantic language embeddings."""

    name = "offline-token-hash-256"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for value in texts:
            counts = Counter(re.findall(r"\w+", value.casefold()))
            vector = [0.0] * 256
            for word, count in counts.items():
                slot = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % 256
                vector[slot] += count
            vectors.append(vector)
        return vectors


def _prices(prefix: str) -> tuple[float, float] | None:
    a, b = os.getenv(f"{prefix}_INPUT_USD_PER_MTOK"), os.getenv(f"{prefix}_OUTPUT_USD_PER_MTOK")
    return (float(a), float(b)) if a and b else None


def make_client(spec: str) -> Client:
    provider, sep, model = spec.partition(":")
    if not sep or not model:
        raise ValueError("Use provider:model, e.g. demo:demo-good")
    if provider == "demo":
        return DemoClient(model)
    if provider == "groq":
        return Groq(model, os.environ["GROQ_API_KEY"], _prices("GROQ"))
    if provider == "openai":
        return OpenAICompatible(
            "openai",
            model,
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            os.environ["OPENAI_API_KEY"],
            _prices("OPENAI"),
        )
    raise ValueError(f"Unknown provider: {provider}")


def make_embedder(spec: str) -> Embedder:
    if spec == "hash":
        return HashEmbedder()
    return OpenAICompatible(
        "embedding:" + spec,
        spec,
        os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        os.environ["OPENAI_API_KEY"],
    )
