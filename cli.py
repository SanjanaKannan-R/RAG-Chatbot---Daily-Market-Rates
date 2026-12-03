"""Terminal CLI for indexing JSON/market reports and chatting with the local RAG bot."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from rag_bot.ollama_client import OllamaError
from rag_bot.service import RAGService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Python RAG Chatbot for n8n JSON workflows and India market rates."
    )
    parser.add_argument(
        "--json-file",
        default="currency-and-metal-rates.original.json",
        help="Path to the workflow or generic JSON file to index.",
    )
    parser.add_argument(
        "--db",
        default="data/rag_store.db",
        help="SQLite vector store path.",
    )
    parser.add_argument(
        "--chat-model",
        default="llama3.1",
        help="Ollama chat model tag.",
    )
    parser.add_argument(
        "--embed-model",
        default="nomic-embed-text",
        help="Ollama embedding model tag (or 'tfidf' for offline local vectors).",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama server base URL.",
    )
    parser.add_argument(
        "--sync-rates",
        action="store_true",
        help="Also fetch and index live bullion + USD/INR rates from the JSON endpoints.",
    )
    parser.add_argument(
        "--ask",
        default=None,
        help="Ask a single question and exit instead of entering interactive chat.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve per query.",
    )

    args = parser.parse_args(argv)
    service = RAGService(db_path=args.db, ollama_base_url=args.ollama_url)

    json_path = Path(args.json_file)
    if json_path.exists():
        res = service.index_json_file(json_path, embed_model=args.embed_model)
        print(f"[index] {res['file']}: {res['inserted']} chunks ({res['embedded']} embedded)")
        if res.get("warning"):
            print(f"[warn] {res['warning']}")
    else:
        print(f"[warn] JSON file not found: {json_path}", file=sys.stderr)

    if args.sync_rates:
        sync_res = service.sync_live_market_rates(json_path, embed_model=args.embed_model)
        print(
            f"[market] {sync_res['report_date']}: {sync_res['inserted']} chunks "
            f"({sync_res['embedded']} embedded)"
        )

    if args.ask:
        return _handle_turn(service, args.ask, args, history=[])

    print("\nInteractive RAG Chat ready. Type 'exit' or 'quit' to stop.\n")
    history: list[dict[str, str]] = []
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit", "q"}:
            break
        _handle_turn(service, query, args, history=history)
    return 0


def _handle_turn(
    service: RAGService,
    query: str,
    args: argparse.Namespace,
    history: list[dict[str, str]],
) -> int:
    try:
        res = service.answer(
            query=query,
            chat_model=args.chat_model,
            embed_model=args.embed_model,
            history=history,
            top_k=args.top_k,
        )
        answer_text = res["answer"]
        sources = res["sources"]
        print(f"\nAssistant:\n{answer_text}\n")
        history.extend([{"role": "user", "content": query}, {"role": "assistant", "content": answer_text}])
    except OllamaError as exc:
        sources = service.retrieve(query=query, top_k=args.top_k, embed_model=args.embed_model)
        print(f"\n[Ollama unavailable: {exc}]")
        print("Top retrieved local chunks:")

    for idx, src in enumerate(sources, start=1):
        print(f"  [{idx}] {src.category} | {src.source_name} | score={src.score} ({src.retrieval_mode})")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
