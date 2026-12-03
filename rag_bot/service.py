"""Shared RAG orchestration service used by both the Streamlit web app and CLI."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Iterator

from rag_bot.chunker import DocumentChunk, chunk_json_data, chunk_json_file
from rag_bot.market_fetcher import (
    build_market_report_chunks,
    extract_endpoints_from_workflow,
    fetch_bullion_data,
    fetch_exchange_data,
    fetch_live_market_data,
    format_direct_rate_response,
)
from rag_bot.ollama_client import OllamaClient, OllamaError, build_rag_messages
from rag_bot.vector_store import RetrievedChunk, SQLiteVectorStore

_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")
_MARKET_WORDS = frozenset({
    "gold",
    "silver",
    "platinum",
    "bullion",
    "metal",
    "metals",
    "price",
    "prices",
    "rate",
    "rates",
    "usd",
    "inr",
    "dollar",
    "dollars",
    "rupee",
    "rupees",
    "currency",
    "currencies",
    "exchange",
    "fx",
    "forex",
    "eur",
    "gbp",
    "aed",
    "sar",
    "sgd",
    "aud",
    "cad",
    "jpy",
    "chf",
    "qar",
    "kwd",
    "myr",
    "24k",
    "23.9k",
    "22k",
    "18k",
    "14k",
    "999",
    "995",
    "916",
    "750",
    "585",
    "today",
    "current",
    "live",
})
_WORKFLOW_WORDS = frozenset({
    "workflow",
    "n8n",
    "node",
    "nodes",
    "json",
    "gmail",
    "email",
    "merge",
    "trigger",
    "javascript",
    "jscode",
    "code",
    "script",
    "endpoint",
    "endpoints",
    "api",
    "apis",
    "explain",
    "connection",
    "connections",
})


_ANALYTICAL_WORDS = frozenset({
    "compare",
    "difference",
    "calculate",
    "compute",
    "why",
    "how",
    "explain",
    "history",
    "trend",
    "recommend",
    "should",
    "gram",
    "grams",
    "sovereign",
    "pavan",
    "gst",
    "tax",
    "convert",
    "converted",
    "source",
    "sources",
    "include",
    "included",
    "includes",
    "exclude",
    "excluded",
    "excludes",
    "where",
    "who",
    "when",
    "mean",
    "means",
    "formula",
    "percent",
    "percentage",
    "session",
    "previous",
    "yesterday",
})
_BULLION_TOKENS = frozenset({
    "gold",
    "silver",
    "platinum",
    "bullion",
    "metal",
    "metals",
    "24k",
    "23.9k",
    "22k",
    "18k",
    "14k",
    "999",
    "995",
    "916",
    "750",
    "585",
    "karat",
})
_FX_TOKENS = frozenset({
    "usd",
    "inr",
    "dollar",
    "dollars",
    "rupee",
    "rupees",
    "currency",
    "currencies",
    "exchange",
    "fx",
    "forex",
    "eur",
    "gbp",
    "aed",
    "sar",
    "sgd",
    "aud",
    "cad",
    "jpy",
    "chf",
    "qar",
    "kwd",
    "myr",
})


def analyze_rate_intent(
    query: str,
    history: list[dict[str, str]] | None = None,
) -> tuple[bool, bool, bool]:
    """Return (is_direct_rate_lookup, need_bullion, need_exchange)."""
    needs_market, needs_workflow = classify_query(query, history=history)
    if not needs_market or needs_workflow:
        return False, False, False

    tokens = set(_WORD_RE.findall(query.lower()))
    if tokens & _ANALYTICAL_WORDS:
        return False, False, False

    need_bullion = bool(tokens & _BULLION_TOKENS)
    need_exchange = bool(tokens & _FX_TOKENS)
    if not need_bullion and not need_exchange:
        need_bullion = True
        need_exchange = True
    return True, need_bullion, need_exchange


def classify_query(query: str, history: list[dict[str, str]] | None = None) -> tuple[bool, bool]:
    """Return (needs_live_market, needs_workflow) based on query terms and recent context."""
    tokens = set(_WORD_RE.findall(query.lower()))
    needs_market = bool(tokens & _MARKET_WORDS)
    needs_workflow = bool(tokens & _WORKFLOW_WORDS)

    if not needs_market and not needs_workflow and history:
        recent = " ".join(m.get("content", "") for m in history[-2:]).lower()
        recent_tokens = set(_WORD_RE.findall(recent))
        needs_market = bool(recent_tokens & _MARKET_WORDS)
        needs_workflow = bool(recent_tokens & _WORKFLOW_WORDS)

    if not needs_market and not needs_workflow:
        needs_workflow = True
    return needs_market, needs_workflow


def _select_live_chunks_for_query(
    query: str,
    live_chunks: list[DocumentChunk],
) -> list[RetrievedChunk]:
    """Select the most relevant real-time market chunks directly without mixing JS templates."""
    lowered = query.lower()
    tokens = set(_WORD_RE.findall(lowered))
    want_gold = bool(tokens & {"gold", "24k", "23.9k", "22k", "18k", "14k", "999", "995", "916", "750", "585", "karat"})
    want_silver_plat = bool(tokens & {"silver", "platinum", "metal", "metals", "bullion"})
    want_fx = bool(tokens & _FX_TOKENS)

    preferred_categories: list[str] = []
    if want_gold:
        preferred_categories.append("gold_rates")
    if want_silver_plat:
        preferred_categories.append("silver_and_platinum_rates")
    if want_fx:
        preferred_categories.append("currency_exchange_rates")
    preferred_categories.append("daily_market_summary")
    if not (want_gold or want_silver_plat or want_fx):
        preferred_categories.extend(["gold_rates", "silver_and_platinum_rates", "currency_exchange_rates"])

    by_cat = {c.category: c for c in live_chunks}
    ordered: list[RetrievedChunk] = []
    seen: set[str] = set()
    for cat in preferred_categories:
        chunk = by_cat.get(cat)
        if chunk and chunk.category not in seen:
            seen.add(chunk.category)
            ordered.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    source_type=chunk.source_type,
                    source_name=chunk.source_name,
                    category=chunk.category,
                    text=chunk.text,
                    metadata=chunk.metadata,
                    score=1.0,
                    retrieval_mode="live_api",
                )
            )
    return ordered[:3]


class RAGService:
    """High-level facade for indexing JSON/market reports and answering RAG queries."""

    def __init__(
        self,
        db_path: str | Path = "data/rag_store.db",
        ollama_base_url: str | None = None,
    ) -> None:
        self.store = SQLiteVectorStore(db_path=db_path)
        self.ollama = OllamaClient(base_url=ollama_base_url)

    def _upsert_with_optional_embeddings(
        self,
        chunks: list[DocumentChunk],
        embed_model: str | None = None,
    ) -> dict[str, Any]:
        warning: str | None = None
        if embed_model and embed_model != "tfidf":
            try:
                result = self.store.upsert_chunks(
                    chunks,
                    embed_fn=lambda texts: self.ollama.embed(texts, model=embed_model),
                    embedding_model=embed_model,
                )
                return {**result, "warning": None}
            except OllamaError as exc:
                warning = f"Ollama embeddings unavailable ({exc}); indexed with local TF-IDF fallback."

        result = self.store.upsert_chunks(chunks, embed_fn=None, embedding_model=None)
        return {**result, "warning": warning}

    def index_json_file(
        self,
        file_path: str | Path,
        embed_model: str | None = None,
    ) -> dict[str, Any]:
        """Parse, chunk, and persist a local JSON file."""
        chunks = chunk_json_file(file_path)
        stats = self._upsert_with_optional_embeddings(chunks, embed_model=embed_model)
        return {"file": str(file_path), **stats}

    def index_json_data(
        self,
        data: Any,
        source_name: str,
        embed_model: str | None = None,
    ) -> dict[str, Any]:
        """Chunk and persist an in-memory JSON object (e.g., uploaded in UI)."""
        chunks = chunk_json_data(data, source_name=source_name)
        stats = self._upsert_with_optional_embeddings(chunks, embed_model=embed_model)
        return {"file": source_name, **stats}

    def fetch_selective_market_payloads(
        self,
        workflow_path: str | Path,
        need_bullion: bool = True,
        need_exchange: bool = True,
        timeout: float = 25.0,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Fetch only the required live API payload(s) for minimal latency."""
        bullion_url, exchange_url = extract_endpoints_from_workflow(workflow_path)
        if need_bullion and need_exchange:
            if not bullion_url or not exchange_url:
                raise ValueError(f"Could not find API URLs in {workflow_path}.")
            return fetch_live_market_data(bullion_url, exchange_url, timeout=timeout)
        bullion_payload = None
        exchange_payload = None
        if need_bullion:
            if not bullion_url:
                raise ValueError(f"Could not find bullion URL in {workflow_path}.")
            bullion_payload = fetch_bullion_data(bullion_url, timeout=timeout)
        if need_exchange:
            if not exchange_url:
                raise ValueError(f"Could not find exchange-rate URL in {workflow_path}.")
            exchange_payload = fetch_exchange_data(exchange_url, timeout=timeout)
        return bullion_payload, exchange_payload

    def format_direct_rates(
        self,
        query: str,
        bullion_payload: dict[str, Any] | None = None,
        exchange_payload: dict[str, Any] | None = None,
    ) -> str:
        """Render live API data directly in the user's exact Daily India Market Report format."""
        return format_direct_rate_response(
            query=query,
            bullion_payload=bullion_payload,
            exchange_payload=exchange_payload,
        )

    def fetch_live_market_chunks(
        self,
        workflow_path: str | Path,
        timeout: float = 25.0,
    ) -> tuple[str, list[DocumentChunk]]:
        """Fetch live bullion & exchange rates from workflow endpoints without touching vector store."""
        bullion_url, exchange_url = extract_endpoints_from_workflow(workflow_path)
        if not bullion_url or not exchange_url:
            raise ValueError(
                f"Could not find bullion and exchange-rate URLs in {workflow_path}."
            )
        bullion_payload, exchange_payload = fetch_live_market_data(
            bullion_url, exchange_url, timeout=timeout
        )
        return build_market_report_chunks(bullion_payload, exchange_payload)

    def sync_live_market_rates(
        self,
        workflow_path: str | Path,
        embed_model: str | None = None,
        timeout: float = 25.0,
    ) -> dict[str, Any]:
        """Extract API endpoints from workflow JSON, fetch live rates, and index chunks."""
        formatted_report, chunks = self.fetch_live_market_chunks(
            workflow_path, timeout=timeout
        )
        stats = self._upsert_with_optional_embeddings(chunks, embed_model=embed_model)
        return {
            "report": formatted_report,
            "report_date": chunks[0].metadata.get("report_date") if chunks else None,
            **stats,
        }

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        source_type: str | None = None,
        embed_model: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant chunks from the persistent vector store."""
        embed_fn = None
        active_model = None
        if embed_model and embed_model != "tfidf":
            active_model = embed_model

            def _safe_embed(texts: list[str]) -> list[list[float]]:
                try:
                    return self.ollama.embed(texts, model=embed_model)
                except OllamaError:
                    return []

            embed_fn = _safe_embed

        return self.store.search(
            query=query,
            top_k=top_k,
            source_type=source_type,
            embed_fn=embed_fn,
            embedding_model=active_model,
        )

    def build_context_for_query(
        self,
        query: str,
        workflow_path: str | Path,
        history: list[dict[str, str]] | None = None,
        live_chunks: list[DocumentChunk] | None = None,
        top_k: int = 3,
        embed_model: str | None = "tfidf",
    ) -> list[RetrievedChunk]:
        """Combine live market API chunks and/or workflow RAG chunks without exposing JS templates to rate queries."""
        needs_market, needs_workflow = classify_query(query, history=history)
        combined: list[RetrievedChunk] = []

        if needs_market:
            chunks = live_chunks
            if chunks is None:
                _, chunks = self.fetch_live_market_chunks(workflow_path, timeout=25.0)
            combined.extend(_select_live_chunks_for_query(query, chunks))

        if needs_workflow:
            wf_hits = self.retrieve(
                query=query,
                top_k=top_k + 2,
                source_type="workflow_json",
                embed_model=embed_model,
            )
            # Exclude raw JS template strings when answering rate queries unless user asks about code
            lowered = query.lower()
            allow_code = any(k in lowered for k in ("code", "javascript", "jscode", "script"))
            if needs_market and not allow_code:
                wf_hits = [h for h in wf_hits if h.category != "workflow_code"]
            combined.extend(wf_hits[:top_k])

        return combined

    def answer(
        self,
        query: str,
        chat_model: str,
        embed_model: str | None = None,
        history: list[dict[str, str]] | None = None,
        top_k: int = 5,
        source_type: str | None = None,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        """Run full RAG retrieval and return complete Ollama response plus sources."""
        retrieved = self.retrieve(
            query=query,
            top_k=top_k,
            source_type=source_type,
            embed_model=embed_model,
        )
        messages = build_rag_messages(query=query, retrieved=retrieved, history=history)
        reply = self.ollama.chat(messages=messages, model=chat_model, temperature=temperature)
        return {"answer": reply, "sources": retrieved}

    def stream_answer(
        self,
        query: str,
        chat_model: str,
        embed_model: str | None = None,
        history: list[dict[str, str]] | None = None,
        top_k: int = 5,
        source_type: str | None = None,
        temperature: float = 0.2,
        context_override: list[RetrievedChunk] | None = None,
    ) -> tuple[list[RetrievedChunk], Iterator[str]]:
        """Run retrieval (or use provided live context) and return (sources, token_iterator)."""
        retrieved = (
            context_override
            if context_override is not None
            else self.retrieve(
                query=query,
                top_k=top_k,
                source_type=source_type,
                embed_model=embed_model,
            )
        )
        messages = build_rag_messages(query=query, retrieved=retrieved, history=history)
        return retrieved, self.ollama.stream_chat(
            messages=messages,
            model=chat_model,
            temperature=temperature,
        )
