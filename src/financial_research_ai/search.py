"""Exact Top-K retrieval over the local SQLite collection."""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

from .embeddings import MODEL, VECTOR
from .ranking import bm25, fuse, ranked
from .similarity import cosine_similarity


@dataclass(frozen=True)
class Hit:
    score: float
    chunk_id: str
    source: str
    page: int
    text: str


def search(client: OpenAI | None, database: Path, question: str, top_k: int, mode: str = "vector",
           *, shortlist: bool = False) -> tuple[list[Hit], int]:
    if not question.strip() or top_k < 1:
        raise ValueError("Provide a question and a positive --top-k.")
    if not database.is_file():
        raise ValueError(f"Missing database {database}. Run embed first or specify --db.")
    uri = database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        if mode not in {"vector", "bm25", "hybrid"}:
            raise ValueError("Unknown retrieval mode.")
        docs, metadata, vectors = {}, {}, {}
        for key, source, page, raw, model, blob in db.execute(
            "SELECT chunk_id, source, page, chunk_json, model, vector FROM embeddings"
        ):
            chunk = json.loads(raw)
            if not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str):
                raise ValueError(f"Missing text in {key}.")
            docs[key] = chunk["text"]
            metadata[key] = (source, page)
            if mode != "bm25":
                if model != MODEL or not isinstance(blob, bytes) or len(blob) != VECTOR.size:
                    raise ValueError(f"Expected {MODEL} vectors of {VECTOR.size} bytes.")
                vectors[key] = blob
        if not docs:
            raise ValueError("No embeddings found. Run embed first.")

    tokens = 0
    lexical = bm25(question, docs) if mode != "vector" else {}
    scores = lexical
    if mode != "bm25":
        if client is None:
            raise ValueError("Vector search requires an OpenAI client.")
        result = client.embeddings.create(model=MODEL, input=question.strip(), encoding_format="float")
        tokens = result.usage.total_tokens
        query = result.data[0].embedding
        scores = {key: cosine_similarity(query, VECTOR.unpack(blob)) for key, blob in vectors.items()}
        if mode == "hybrid":
            depth = max(10, 2 * top_k)
            scores = fuse(ranked(scores, depth), ranked(lexical, depth))
    limit = max(10, 2 * top_k) if shortlist else top_k
    hits = [Hit(scores[key], key, *metadata[key], docs[key]) for key in ranked(scores, limit)]
    return hits, tokens
