"""Fast, minimalist Streamlit RAG Chatbot UI using live APIs for rates and RAG for workflow knowledge."""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any

import streamlit as st

from rag_bot.chunker import DocumentChunk
from rag_bot.market_fetcher import build_market_report_chunks
from rag_bot.ollama_client import OllamaError, pick_fastest_chat_model
from rag_bot.service import RAGService, analyze_rate_intent, classify_query

WORKSPACE_DIR = Path(__file__).resolve().parent
DEFAULT_JSON_FILE = "currency-and-metal-rates.original.json"

st.set_page_config(
    page_title="Market & Workflow RAG Chatbot",
    page_icon=":bar_chart:",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        [data-testid="stSidebar"], [data-testid="collapsedControl"] {
            display: none !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def _get_service(db_path_str: str, ollama_url: str) -> RAGService:
    """Create RAGService once and index the workflow JSON if the store is empty."""
    service = RAGService(db_path=db_path_str, ollama_base_url=ollama_url)
    workflow_path = WORKSPACE_DIR / DEFAULT_JSON_FILE
    if service.store.get_stats()["total_chunks"] == 0 and workflow_path.exists():
        service.index_json_file(workflow_path, embed_model="tfidf")
    return service


@st.cache_data(ttl=60)
def _fetch_selective_market_cached(
    db_path_str: str,
    ollama_url: str,
    workflow_path_str: str,
    need_bullion: bool,
    need_exchange: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Fetch only the required live API payload(s) for a query (cached 60s)."""
    service = _get_service(db_path_str, ollama_url)
    return service.fetch_selective_market_payloads(
        workflow_path_str,
        need_bullion=need_bullion,
        need_exchange=need_exchange,
        timeout=25.0,
    )


def _resolve_chat_model(service: RAGService) -> str:
    """Pick the fastest available Ollama chat model and warm it up asynchronously."""
    cached = st.session_state.get("chat_model")
    if cached:
        model = str(cached)
    else:
        model_info = service.ollama.list_models()
        model = pick_fastest_chat_model(model_info)
        if model_info.get("available"):
            st.session_state.chat_model = model

    if st.session_state.get("chat_model") and st.session_state.get("warmed_model") != model:
        st.session_state.warmed_model = model
        threading.Thread(target=service.ollama.warm_up, args=(model,), daemon=True).start()
    return model


def main() -> None:
    st.title("Market & Workflow RAG Chatbot")

    db_path_str = str(Path(os.getenv("RAG_DB_PATH") or (WORKSPACE_DIR / "data" / "rag_store.db")))
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    workflow_path = WORKSPACE_DIR / DEFAULT_JSON_FILE

    service = _get_service(db_path_str, ollama_url)
    chat_model = _resolve_chat_model(service)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask a question")
    if not prompt:
        return

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        is_direct, need_bullion, need_exchange = analyze_rate_intent(prompt, history=history)
        needs_market, _ = classify_query(prompt, history=history)

        live_chunks: list[DocumentChunk] | None = None
        reply = ""

        if is_direct or needs_market:
            req_bullion, req_exchange = (need_bullion, need_exchange) if is_direct else (True, True)
            try:
                with st.spinner("Fetching real-time bullion & currency rates..."):
                    bullion_payload, exchange_payload = _fetch_selective_market_cached(
                        db_path_str, ollama_url, str(workflow_path), req_bullion, req_exchange
                    )
                    if is_direct:
                        reply = service.format_direct_rates(
                            prompt,
                            bullion_payload=bullion_payload,
                            exchange_payload=exchange_payload,
                        )
                    else:
                        if bullion_payload is None or exchange_payload is None:
                            raise ValueError("Both bullion and exchange-rate payloads are required.")
                        _, live_chunks = build_market_report_chunks(bullion_payload, exchange_payload)
            except Exception as exc:
                reply = (
                    f"Could not fetch live market rates from the APIs right now (`{exc}`). "
                    "Please check your internet connection or API key and try again."
                )
                st.error(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
                return

        if is_direct:
            st.markdown(reply)
        else:
            context_chunks = service.build_context_for_query(
                query=prompt,
                workflow_path=workflow_path,
                history=history,
                live_chunks=live_chunks,
                top_k=3,
                embed_model="tfidf",
            )

            try:
                _, token_stream = service.stream_answer(
                    query=prompt,
                    chat_model=chat_model,
                    embed_model="tfidf",
                    history=history,
                    top_k=3,
                    source_type="all",
                    temperature=0.2,
                    context_override=context_chunks,
                )
                reply = str(st.write_stream(token_stream))
            except OllamaError as exc:
                formatted_context = "\n\n".join(c.text for c in context_chunks)
                reply = (
                    f"Ollama (`{chat_model}`) is unavailable (`{exc}`). "
                    f"Here is the direct data retrieved:\n\n```text\n{formatted_context}\n```"
                )
                st.warning(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
