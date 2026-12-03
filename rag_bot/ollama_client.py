"""HTTP client and RAG prompt builder for a local Ollama instance."""

from __future__ import annotations

import json
import os
from typing import Any, Iterator

import httpx

from rag_bot.vector_store import RetrievedChunk

_EMBED_MODEL_HINTS = ("embed", "bge-", "minilm", "e5-", "arctic-embed", "paraphrase")
_FAST_MODEL_PREFERENCES = (
    "qwen2.5:1.5b",
    "qwen2.5:3b",
    "llama3.2:1b",
    "llama3.2:3b",
    "gemma3:1b",
    "gemma2:2b",
    "phi3:mini",
    "qwen2.5",
    "llama3.2",
)


class OllamaError(RuntimeError):
    """Raised when Ollama returns an error or cannot be reached."""


def _is_embedding_model(name: str) -> bool:
    lowered = name.lower()
    return any(hint in lowered for hint in _EMBED_MODEL_HINTS)


def pick_fastest_chat_model(model_info: dict[str, Any], default: str = "qwen2.5:3b") -> str:
    """Choose the fastest available chat model from Ollama tags or OLLAMA_MODEL env."""
    env_model = os.getenv("OLLAMA_MODEL", "").strip()
    chat_models: list[str] = model_info.get("chat_models") or []
    if env_model and (not chat_models or env_model in chat_models):
        return env_model
    if not chat_models:
        return env_model or default

    for preferred in _FAST_MODEL_PREFERENCES:
        for installed in chat_models:
            if installed.lower() == preferred or installed.lower().startswith(f"{preferred}:"):
                return installed
    # Fallback to smallest model on disk (list_models sorts smallest-first)
    return chat_models[0]


class OllamaClient:
    """Lightweight pooled HTTP client for Ollama's REST API."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        resolved = base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"
        self.base_url = resolved.rstrip("/")
        self.timeout = timeout
        self._client = httpx.Client(timeout=self.timeout)

    def list_models(self) -> dict[str, Any]:
        """Inspect installed local Ollama models via GET /api/tags, sorted smallest-first."""
        try:
            resp = self._client.get(f"{self.base_url}/api/tags", timeout=2.0)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            return {
                "available": False,
                "chat_models": [],
                "embedding_models": [],
                "all_models": [],
                "error": str(exc),
            }

        raw_models = [
            m for m in payload.get("models", [])
            if isinstance(m, dict) and m.get("name")
        ]
        raw_models.sort(key=lambda m: int(m.get("size") or 0))
        all_names = [m["name"] for m in raw_models]
        embed_models = [name for name in all_names if _is_embedding_model(name)]
        chat_models = [name for name in all_names if not _is_embedding_model(name)]
        return {
            "available": True,
            "chat_models": chat_models,
            "embedding_models": embed_models,
            "all_models": all_names,
            "error": None,
        }

    def embed(self, texts: list[str], model: str) -> list[list[float]]:
        """Generate embedding vectors via Ollama /api/embed (with /api/embeddings fallback)."""
        if not texts:
            return []
        try:
            resp = self._client.post(
                f"{self.base_url}/api/embed",
                json={"model": model, "input": texts, "keep_alive": "15m"},
            )
            if resp.status_code == 404:
                vectors: list[list[float]] = []
                for text in texts:
                    legacy = self._client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": model, "prompt": text},
                    )
                    legacy.raise_for_status()
                    vectors.append(legacy.json()["embedding"])
                return vectors
            resp.raise_for_status()
            data = resp.json()
            embeddings = data.get("embeddings")
            if not isinstance(embeddings, list):
                raise OllamaError(f"Unexpected /api/embed payload: {data}")
            return embeddings
        except httpx.HTTPError as exc:
            raise OllamaError(f"Ollama embedding request failed ({model}): {exc}") from exc

    def warm_up(self, model: str) -> None:
        """Pre-load the Ollama model into memory without generating tokens."""
        try:
            self._client.post(
                f"{self.base_url}/api/generate",
                json={"model": model, "keep_alive": "30m"},
                timeout=15.0,
            )
        except Exception:
            pass

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.2,
        num_ctx: int = 1024,
        num_predict: int = 220,
    ) -> str:
        """Send a non-streaming chat completion request to Ollama /api/chat."""
        try:
            resp = self._client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "keep_alive": "30m",
                    "options": {
                        "temperature": temperature,
                        "num_ctx": num_ctx,
                        "num_predict": num_predict,
                    },
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            return str(payload["message"]["content"])
        except (httpx.HTTPError, KeyError) as exc:
            raise OllamaError(f"Ollama chat request failed ({model}): {exc}") from exc

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.2,
        num_ctx: int = 1024,
        num_predict: int = 220,
    ) -> Iterator[str]:
        """Yield streamed token deltas from Ollama /api/chat."""
        try:
            with self._client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json={
                    "model": model,
                    "messages": messages,
                    "stream": True,
                    "keep_alive": "30m",
                    "options": {
                        "temperature": temperature,
                        "num_ctx": num_ctx,
                        "num_predict": num_predict,
                    },
                },
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    delta = chunk.get("message", {}).get("content", "")
                    if delta:
                        yield delta
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise OllamaError(f"Ollama streaming chat failed ({model}): {exc}") from exc


def build_rag_messages(
    query: str,
    retrieved: list[RetrievedChunk],
    history: list[dict[str, str]] | None = None,
    max_history_turns: int = 4,
) -> list[dict[str, str]]:
    """Build concise system + history + grounded context messages for fast inference."""
    if retrieved:
        context_blocks = [
            f"[{item.category} | {item.source_name}]\n{item.text}"
            for item in retrieved
        ]
        context_section = "\n\n---\n\n".join(context_blocks)
    else:
        context_section = "(No matching context chunks were retrieved from the vector store.)"

    system_prompt = (
        "You are a fast, accurate assistant for an n8n workflow JSON and Daily India Market Reports "
        "(IBJA gold, silver, platinum prices and USD/INR exchange rates).\n"
        "Answer concisely using only the numeric figures and facts in the Context. "
        "NEVER output JavaScript or template placeholders such as ${...} when quoting market prices. "
        "For rates, include the report date, purity, unit, and daily change, and note that IBJA bullion "
        "rates exclude 3% GST and making charges. If data is missing from the Context, state that clearly."
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if history:
        for turn in history[-max_history_turns:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

    user_prompt = f"Context:\n{context_section}\n\nQuestion: {query}"
    messages.append({"role": "user", "content": user_prompt})
    return messages
