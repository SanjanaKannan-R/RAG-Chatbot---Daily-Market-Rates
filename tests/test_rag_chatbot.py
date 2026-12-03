"""Comprehensive tests for the Python JSON & Market Rates RAG chatbot."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

import cli
from rag_bot.chunker import chunk_json_data, chunk_json_file, split_text
from rag_bot.market_fetcher import (
    build_market_report_chunks,
    extract_endpoints_from_workflow,
    format_direct_rate_response,
    format_indian_number,
)
from rag_bot.ollama_client import OllamaError, build_rag_messages, pick_fastest_chat_model
from rag_bot.service import RAGService, analyze_rate_intent, classify_query
from rag_bot.vector_store import SQLiteVectorStore

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
ORIGINAL_JSON = WORKSPACE_DIR / "currency-and-metal-rates.original.json"
EXTENDED_JSON = WORKSPACE_DIR / "currency-and-metal-rates-rag-ollama.json"

MOCK_BULLION = {
    "data": {
        "date": "2026-12-02",
        "rates": [
            {"metal": "gold", "purity": "999", "rupees": 81250, "change": 450, "session": "PM", "previousDate": "2026-12-01"},
            {"metal": "gold", "purity": "916", "rupees": 74425, "change": -120, "session": "PM", "previousDate": "2026-12-01"},
            {"metal": "gold", "purity": "750", "rupees": 60938, "change": 0, "session": "PM", "previousDate": "2026-12-01"},
            {"metal": "silver", "purity": "999", "rupees": 92500, "change": 1100, "session": "PM", "previousDate": "2026-12-01"},
            {"metal": "platinum", "purity": "999", "rupees": 28900, "change": -200, "session": "PM", "previousDate": "2026-12-01"},
        ],
    }
}

MOCK_EXCHANGE = {
    "result": "success",
    "time_last_update_utc": "Wed, 02 Dec 2026 00:00:01 +0000",
    "conversion_rates": {
        "USD": 1,
        "INR": 85.4321,
        "EUR": 0.945,
        "GBP": 0.789,
        "AED": 3.6725,
    },
}


def test_split_text_and_generic_json_chunking() -> None:
    parts = split_text("word " * 400, chunk_size=300, chunk_overlap=50)
    assert len(parts) > 1
    assert all(len(p) <= 300 for p in parts)

    generic_chunks = chunk_json_data({"service": "bullion", "items": [{"purity": 999}]}, "custom.json")
    assert len(generic_chunks) == 1
    assert generic_chunks[0].source_type == "generic_json"
    assert "root.items[0].purity: 999" in generic_chunks[0].text


def test_n8n_workflow_json_chunking() -> None:
    chunks = chunk_json_file(ORIGINAL_JSON)
    categories = {c.category for c in chunks}
    assert {"workflow_overview", "workflow_node", "workflow_code", "workflow_integrations"}.issubset(categories)

    integrations = next(c for c in chunks if c.category == "workflow_integrations")
    assert "https://api.dharun.dev/v1/bullion" in integrations.text
    assert "exchangerate-api.com" in integrations.text

    code_chunks = [c for c in chunks if c.category == "workflow_code"]
    assert any("Code in JavaScript" in c.text and "gold24" in c.text for c in code_chunks)

    extended_chunks = chunk_json_file(EXTENDED_JSON)
    assert len(extended_chunks) > len(chunks)


def test_indian_number_formatting_and_market_chunks() -> None:
    assert format_indian_number(81250) == "81,250"
    assert format_indian_number(125000) == "1,25,000"
    assert format_indian_number(1234.5) == "1,234.5"

    bullion_url, exchange_url = extract_endpoints_from_workflow(ORIGINAL_JSON)
    assert bullion_url == "https://api.dharun.dev/v1/bullion"
    assert exchange_url and "exchangerate-api.com" in exchange_url

    report, chunks = build_market_report_chunks(MOCK_BULLION, MOCK_EXCHANGE)
    assert "DAILY INDIA MARKET REPORT" in report
    assert len(chunks) == 5
    gold_chunk = next(c for c in chunks if c.category == "gold_rates")
    assert "81,250" in gold_chunk.text
    assert "7,442.5" in gold_chunk.text  # 22K per 1g = 74425 / 10

    curr_chunk = next(c for c in chunks if c.category == "currency_exchange_rates")
    assert "85.4321" in curr_chunk.text
    assert "1 EUR =" in curr_chunk.text

    with pytest.raises(ValueError):
        build_market_report_chunks({"data": {"date": "2026-12-02", "rates": []}}, MOCK_EXCHANGE)


def test_sqlite_vector_store_tfidf_and_dense_modes(tmp_path: Path) -> None:
    store = SQLiteVectorStore(db_path=tmp_path / "test_rag.db")
    wf_chunks = chunk_json_file(ORIGINAL_JSON)
    _, market_chunks = build_market_report_chunks(MOCK_BULLION, MOCK_EXCHANGE)

    res_wf = store.upsert_chunks(wf_chunks)
    res_mkt = store.upsert_chunks(market_chunks)
    assert res_wf["inserted"] == len(wf_chunks)
    assert res_mkt["inserted"] == 5

    # Re-indexing same source replaces without duplicates
    store.upsert_chunks(wf_chunks)
    assert store.get_stats()["total_chunks"] == len(wf_chunks) + 5

    gold_hits = store.search("What is 22K gold 916 purity price?", top_k=3, source_type="market_report")
    assert gold_hits
    assert gold_hits[0].category == "gold_rates"
    assert gold_hits[0].retrieval_mode == "tfidf_hybrid"

    gmail_hits = store.search("Who receives the Gmail message?", top_k=3, source_type="workflow_json")
    assert gmail_hits
    assert any("srirenugadevikannan@gmail.com" in h.text for h in gmail_hits)

    # Dense embedding mode with synthetic orthogonal-ish vectors
    def fake_embed(texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            low = t.lower()
            out.append([
                1.0 if "gold" in low else 0.1,
                1.0 if "silver" in low or "platinum" in low else 0.1,
                1.0 if "usd" in low or "currency" in low else 0.1,
            ])
        return out

    store.clear()
    store.upsert_chunks(market_chunks, embed_fn=fake_embed, embedding_model="mock-embed")
    dense_hits = store.search(
        "silver and platinum rates",
        top_k=2,
        embed_fn=fake_embed,
        embedding_model="mock-embed",
    )
    assert dense_hits[0].category == "silver_and_platinum_rates"
    assert dense_hits[0].retrieval_mode == "ollama_hybrid"

    # Model mismatch falls back gracefully to TF-IDF instead of crashing
    fallback_hits = store.search(
        "24K gold price",
        top_k=2,
        embed_fn=fake_embed,
        embedding_model="different-model",
    )
    assert fallback_hits[0].retrieval_mode == "tfidf_hybrid"


def test_rag_service_end_to_end_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "service_rag.db"
    service = RAGService(db_path=db_path)

    # Simulate Ollama embed failing -> automatic TF-IDF fallback on index
    monkeypatch.setattr(
        service.ollama,
        "embed",
        MagicMock(side_effect=OllamaError("connection refused")),
    )
    idx_res = service.index_json_file(ORIGINAL_JSON, embed_model="nomic-embed-text")
    assert idx_res["inserted"] > 0
    assert idx_res["embedded"] == 0
    assert idx_res["warning"] is not None

    # Mock live market API fetches
    def fake_get(url: str, timeout: float = 20.0) -> MagicMock:
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json.return_value = MOCK_BULLION if "bullion" in url else MOCK_EXCHANGE
        return resp

    monkeypatch.setattr("rag_bot.market_fetcher.requests.get", fake_get)
    sync_res = service.sync_live_market_rates(ORIGINAL_JSON, embed_model="tfidf")
    assert sync_res["report_date"] == "2026-12-02"
    assert sync_res["inserted"] == 5

    # Mock Ollama chat completion
    monkeypatch.setattr(
        service.ollama,
        "chat",
        MagicMock(return_value="22K Gold (916) is Rs. 74,425 per 10g on 2026-12-02."),
    )
    answer_res = service.answer(
        query="What is today's 22K gold rate?",
        chat_model="llama3.1",
        embed_model="tfidf",
        source_type="market_report",
    )
    assert "74,425" in answer_res["answer"]
    assert answer_res["sources"][0].category in {"gold_rates", "daily_market_summary"}
    assert any(s.category == "gold_rates" for s in answer_res["sources"])

    # Prompt builder includes history and retrieved context
    msgs = build_rag_messages(
        query="What about 24K?",
        retrieved=answer_res["sources"],
        history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
    )
    assert msgs[0]["role"] == "system"
    assert any(m["content"] == "Hi" for m in msgs)
    assert "Context:" in msgs[-1]["content"]

    # Intent separation guarantees market rate queries never pull ${money(...)} JS templates
    assert classify_query("What is today's 24K gold rate?") == (True, False)
    assert classify_query("Which APIs are used in my workflow?") == (False, True)
    assert classify_query("How does my workflow fetch market rates?") == (True, True)

    assert analyze_rate_intent("What is today's 24K gold rate?") == (True, True, False)
    assert analyze_rate_intent("What is today's USD rate.") == (True, False, True)
    assert analyze_rate_intent("Show today's silver and EUR rates") == (True, True, True)
    assert analyze_rate_intent("Compare 24K and 22K gold with 3% GST") == (False, False, False)
    assert analyze_rate_intent("Where do the gold rates come from?") == (False, False, False)
    assert analyze_rate_intent("Which APIs are in my workflow?") == (False, False, False)

    called_urls: list[str] = []

    def tracking_get(url: str, timeout: float = 20.0) -> MagicMock:
        called_urls.append(url)
        return fake_get(url, timeout=timeout)

    monkeypatch.setattr("rag_bot.market_fetcher.requests.get", tracking_get)
    b_only, e_only = service.fetch_selective_market_payloads(
        ORIGINAL_JSON, need_bullion=True, need_exchange=False
    )
    assert b_only is not None and e_only is None
    assert len(called_urls) == 1 and "bullion" in called_urls[0]

    called_urls.clear()
    b_none, e_only2 = service.fetch_selective_market_payloads(
        ORIGINAL_JSON, need_bullion=False, need_exchange=True
    )
    assert b_none is None and e_only2 is not None
    assert len(called_urls) == 1 and "exchangerate" in called_urls[0]

    silver_only = format_direct_rate_response(
        "What is today's 999 silver rate?", bullion_payload=MOCK_BULLION
    )
    assert "999 Purity Silver" in silver_only
    assert "24 Karat Gold" not in silver_only

    mixed_direct = format_direct_rate_response(
        "What are today's metal and SGD rates?",
        bullion_payload=MOCK_BULLION,
        exchange_payload={
            **MOCK_EXCHANGE,
            "conversion_rates": {**MOCK_EXCHANGE["conversion_rates"], "SGD": 1.35},
        },
    )
    assert "24 Karat Gold" in mixed_direct
    assert "999 Purity Silver" in mixed_direct
    assert "999 Purity Platinum" in mixed_direct
    assert "1 US Dollar (USD) = Rs. 85.4321" in mixed_direct
    assert "1 SGD =" in mixed_direct

    gold_ctx = service.build_context_for_query(
        query="What is today's 24K and 22K gold rate?",
        workflow_path=ORIGINAL_JSON,
    )
    assert gold_ctx
    assert all(c.retrieval_mode == "live_api" for c in gold_ctx)
    assert any("81,250" in c.text and "74,425" in c.text for c in gold_ctx)
    assert all("${money" not in c.text for c in gold_ctx)

    mixed_ctx = service.build_context_for_query(
        query="How does my workflow fetch market rates?",
        workflow_path=ORIGINAL_JSON,
    )
    assert any(c.retrieval_mode == "live_api" for c in mixed_ctx)
    assert any(c.source_type == "workflow_json" for c in mixed_ctx)
    assert all("${money" not in c.text for c in mixed_ctx)

    # Fast model picker prefers lightweight installed models
    assert pick_fastest_chat_model({"chat_models": ["llama3.1:8b", "qwen2.5:3b"]}) == "qwen2.5:3b"
    assert pick_fastest_chat_model({"chat_models": []}) == "qwen2.5:3b"

    # CLI smoke test in offline fallback mode
    exit_code = cli.main(
        [
            "--json-file",
            str(ORIGINAL_JSON),
            "--db",
            str(tmp_path / "cli_rag.db"),
            "--embed-model",
            "tfidf",
            "--ask",
            "Which bullion API is used?",
        ]
    )
    assert exit_code == 0


def test_streamlit_app_renders_and_handles_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("RAG_DB_PATH", str(tmp_path / "app_test.db"))
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:19999")

    requested_urls: list[str] = []

    def fake_get(url: str, timeout: float = 25.0) -> MagicMock:
        requested_urls.append(url)
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json.return_value = MOCK_BULLION if "bullion" in url else MOCK_EXCHANGE
        return resp

    monkeypatch.setattr("rag_bot.market_fetcher.requests.get", fake_get)

    at = AppTest.from_file(str(WORKSPACE_DIR / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert at.title[0].value == "Market & Workflow RAG Chatbot"
    assert len(at.sidebar) == 0
    assert len(at.button) == 0
    assert at.chat_input[0].placeholder == "Ask a question"

    # Workflow question uses RAG
    at.chat_input[0].set_value("Which APIs are in my workflow?").run()
    assert not at.exception
    assert len(at.chat_message) >= 2
    assert requested_urls == []

    # Direct gold query uses selective bullion-only API + direct formatter (works even if Ollama is offline)
    at.chat_input[0].set_value("What is today's 24K and 22K gold rate?").run()
    assert not at.exception
    assert any("bullion" in u for u in requested_urls)
    assert not any("exchangerate" in u for u in requested_urls)
    last_assistant = at.chat_message[-1]
    assert not last_assistant.error
    assert not last_assistant.warning
    rendered_text = "\n".join(str(x.value) for x in last_assistant.markdown)
    assert "81,250" in rendered_text
    assert "74,425" in rendered_text
    assert "${money" not in rendered_text

    # Direct FX query uses selective exchange-rate API + direct formatter
    requested_urls.clear()
    at.chat_input[0].set_value("What is today's USD to INR rate?").run()
    assert not at.exception
    assert any("exchangerate" in u for u in requested_urls)
    assert not any("bullion" in u for u in requested_urls)
    fx_assistant = at.chat_message[-1]
    assert not fx_assistant.error
    assert not fx_assistant.warning
    assert "85.4321" in "\n".join(str(x.value) for x in fx_assistant.markdown)

    # Analytical market query routes through RAG + Ollama (falling back gracefully when Ollama is offline)
    at.chat_input[0].set_value("Compare 24K and 22K gold prices with GST").run()
    assert not at.exception
    analytical_assistant = at.chat_message[-1]
    assert not analytical_assistant.error
    assert analytical_assistant.warning
    assert "81,250" in str(analytical_assistant.warning[0].value)
