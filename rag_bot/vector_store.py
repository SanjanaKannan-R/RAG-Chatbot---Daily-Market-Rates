"""Persistent SQLite + NumPy vector store with Ollama embedding and TF-IDF hybrid retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rag_bot.chunker import DocumentChunk

EmbedFn = Callable[[list[str]], list[list[float]]]
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


@dataclass(slots=True)
class RetrievedChunk:
    """Search result returned from the vector store."""

    chunk_id: str
    source_type: str
    source_name: str
    category: str
    text: str
    metadata: dict[str, Any]
    score: float
    retrieval_mode: str  # "ollama_hybrid" | "tfidf_hybrid"


def _tokenize(text: str) -> set[str]:
    return {tok.lower() for tok in _TOKEN_RE.findall(text) if len(tok) > 1 or tok.isdigit()}


def _lexical_overlap(query_tokens: set[str], doc_text: str) -> float:
    if not query_tokens:
        return 0.0
    doc_tokens = _tokenize(doc_text)
    if not doc_tokens:
        return 0.0
    matched = len(query_tokens & doc_tokens)
    return matched / len(query_tokens)


class SQLiteVectorStore:
    """Local persistent vector store backed by SQLite, NumPy, and scikit-learn TF-IDF."""

    def __init__(self, db_path: str | Path = "data/rag_store.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding_blob BLOB,
                    embedding_model TEXT,
                    embedding_dim INTEGER,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_type, source_name)"
            )

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        embed_fn: EmbedFn | None = None,
        embedding_model: str | None = None,
        replace_source: bool = True,
    ) -> dict[str, Any]:
        """Insert or update document chunks, optionally generating dense embeddings."""
        if not chunks:
            return {"inserted": 0, "embedded": 0, "embedding_model": None}

        vectors: list[list[float]] | None = None
        used_model = embedding_model
        if embed_fn is not None:
            texts = [c.text for c in chunks]
            vectors = embed_fn(texts)
            if len(vectors) != len(chunks):
                raise ValueError(
                    f"Embedding count mismatch: expected {len(chunks)}, got {len(vectors)}"
                )

        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            if replace_source:
                sources = {(c.source_type, c.source_name) for c in chunks}
                for stype, sname in sources:
                    conn.execute(
                        "DELETE FROM chunks WHERE source_type = ? AND source_name = ?",
                        (stype, sname),
                    )

            embedded_count = 0
            for idx, chunk in enumerate(chunks):
                blob: bytes | None = None
                dim: int | None = None
                model_name: str | None = None
                if vectors is not None:
                    arr = np.asarray(vectors[idx], dtype=np.float32)
                    if arr.ndim != 1 or arr.size == 0:
                        raise ValueError(f"Invalid embedding vector shape for {chunk.chunk_id}")
                    norm = float(np.linalg.norm(arr))
                    if norm > 0:
                        arr = arr / norm
                    blob = arr.tobytes()
                    dim = int(arr.size)
                    model_name = used_model or "ollama"
                    embedded_count += 1

                conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, source_type, source_name, category, text,
                        metadata_json, embedding_blob, embedding_model, embedding_dim, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        source_type = excluded.source_type,
                        source_name = excluded.source_name,
                        category = excluded.category,
                        text = excluded.text,
                        metadata_json = excluded.metadata_json,
                        embedding_blob = excluded.embedding_blob,
                        embedding_model = excluded.embedding_model,
                        embedding_dim = excluded.embedding_dim,
                        updated_at = excluded.updated_at
                    """,
                    (
                        chunk.chunk_id,
                        chunk.source_type,
                        chunk.source_name,
                        chunk.category,
                        chunk.text,
                        json.dumps(chunk.metadata, ensure_ascii=False),
                        blob,
                        model_name,
                        dim,
                        now,
                    ),
                )

        return {
            "inserted": len(chunks),
            "embedded": embedded_count,
            "embedding_model": used_model if embedded_count else None,
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_type: str | None = None,
        embed_fn: EmbedFn | None = None,
        embedding_model: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks using Ollama vector similarity when compatible, else TF-IDF hybrid."""
        cleaned_query = query.strip()
        if not cleaned_query or top_k <= 0:
            return []

        rows = self._fetch_rows(source_type=source_type)
        if not rows:
            return []

        query_tokens = _tokenize(cleaned_query)
        semantic_scores, mode = self._compute_semantic_scores(
            cleaned_query, rows, embed_fn=embed_fn, embedding_model=embedding_model
        )

        scored: list[RetrievedChunk] = []
        for idx, row in enumerate(rows):
            lex = _lexical_overlap(query_tokens, row["text"])
            sem = float(semantic_scores[idx])
            combined = 0.85 * sem + 0.15 * lex
            scored.append(
                RetrievedChunk(
                    chunk_id=row["chunk_id"],
                    source_type=row["source_type"],
                    source_name=row["source_name"],
                    category=row["category"],
                    text=row["text"],
                    metadata=json.loads(row["metadata_json"]),
                    score=round(combined, 4),
                    retrieval_mode=mode,
                )
            )

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    def _fetch_rows(self, source_type: str | None = None) -> list[sqlite3.Row]:
        with self._connect() as conn:
            if source_type and source_type != "all":
                return conn.execute(
                    "SELECT * FROM chunks WHERE source_type = ? ORDER BY updated_at DESC, chunk_id ASC",
                    (source_type,),
                ).fetchall()
            return conn.execute(
                "SELECT * FROM chunks ORDER BY updated_at DESC, chunk_id ASC"
            ).fetchall()

    def _compute_semantic_scores(
        self,
        query: str,
        rows: list[sqlite3.Row],
        embed_fn: EmbedFn | None,
        embedding_model: str | None,
    ) -> tuple[np.ndarray, str]:
        if embed_fn is not None:
            can_use_dense = all(row["embedding_blob"] is not None for row in rows)
            if can_use_dense and embedding_model:
                can_use_dense = all(row["embedding_model"] == embedding_model for row in rows)

            if can_use_dense:
                q_vecs = embed_fn([query])
                if q_vecs:
                    q_arr = np.asarray(q_vecs[0], dtype=np.float32)
                    q_norm = float(np.linalg.norm(q_arr))
                    if q_norm > 0 and all(row["embedding_dim"] == q_arr.size for row in rows):
                        q_arr = q_arr / q_norm
                        matrix = np.vstack(
                            [np.frombuffer(row["embedding_blob"], dtype=np.float32) for row in rows]
                        )
                        sims = np.clip(matrix @ q_arr, 0.0, 1.0)
                        return sims, "ollama_hybrid"

        corpus = [row["text"] for row in rows]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        try:
            doc_matrix = vectorizer.fit_transform(corpus)
            q_matrix = vectorizer.transform([query])
            sims = cosine_similarity(doc_matrix, q_matrix).ravel()
            return np.clip(sims, 0.0, 1.0), "tfidf_hybrid"
        except ValueError:
            return np.zeros(len(rows), dtype=np.float32), "tfidf_hybrid"

    def get_stats(self) -> dict[str, Any]:
        """Return summary statistics for indexed sources and embeddings."""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()["cnt"]
            embedded = conn.execute(
                "SELECT COUNT(*) AS cnt FROM chunks WHERE embedding_blob IS NOT NULL"
            ).fetchone()["cnt"]
            by_source = conn.execute(
                """
                SELECT source_type, source_name, COUNT(*) AS chunk_count, MAX(updated_at) AS last_updated
                FROM chunks
                GROUP BY source_type, source_name
                ORDER BY last_updated DESC
                """
            ).fetchall()
            models = conn.execute(
                "SELECT DISTINCT embedding_model FROM chunks WHERE embedding_model IS NOT NULL"
            ).fetchall()

        return {
            "total_chunks": total,
            "embedded_chunks": embedded,
            "embedding_models": [r["embedding_model"] for r in models],
            "sources": [dict(r) for r in by_source],
        }

    def clear(self, source_type: str | None = None, source_name: str | None = None) -> int:
        """Delete all chunks or a specific source from the store."""
        with self._connect() as conn:
            if source_type and source_name:
                cur = conn.execute(
                    "DELETE FROM chunks WHERE source_type = ? AND source_name = ?",
                    (source_type, source_name),
                )
            elif source_type:
                cur = conn.execute("DELETE FROM chunks WHERE source_type = ?", (source_type,))
            else:
                cur = conn.execute("DELETE FROM chunks")
            return cur.rowcount
