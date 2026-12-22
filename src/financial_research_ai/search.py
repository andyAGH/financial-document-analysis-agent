"""Exact Top-K retrieval over the local SQLite collection."""

import heapq
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

from .embeddings import MODEL, PRICE_PER_MILLION, VECTOR
from .similarity import cosine_similarity


@dataclass(frozen=True)
class Hit:
    score: float
    chunk_id: str
    source: str
    page: int
    text: str


def search(client: OpenAI, database: Path, question: str, top_k: int) -> tuple[list[Hit], int]:
    if not question.strip() or top_k < 1:
        raise ValueError("Provide a question and a positive --top-k.")
    if not database.is_file():
        raise ValueError(f"Missing database {database}. Run embed first or specify --db.")
    uri = database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        groups = db.execute("SELECT DISTINCT model, length(vector) FROM embeddings").fetchall()
        if not groups:
            raise ValueError("No embeddings found. Run embed first.")
        if groups != [(MODEL, VECTOR.size)]:
            raise ValueError(f"Expected {MODEL} vectors of {VECTOR.size} bytes.")

        result = client.embeddings.create(model=MODEL, input=question.strip(), encoding_format="float")
        query = result.data[0].embedding
        rows = db.execute("SELECT chunk_id, source, page, chunk_json, vector FROM embeddings")
        scored = (
            (cosine_similarity(query, VECTOR.unpack(blob)), key, source, page, raw)
            for key, source, page, raw, blob in rows
        )
        # Ascending negative score gives highest similarity first. IDs break ties.
        best = heapq.nsmallest(top_k, scored, key=lambda row: (-row[0], row[1]))
        hits = []
        for score, key, source, page, raw in best:
            chunk = json.loads(raw)
            if not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str):
                raise ValueError(f"Missing text in {key}.")
            hits.append(Hit(score, key, source, page, chunk["text"]))
        return hits, result.usage.total_tokens


def show_search(client: OpenAI, database: Path, question: str, top_k: int) -> None:
    hits, tokens = search(client, database, question, top_k)
    cost = tokens * PRICE_PER_MILLION / 1_000_000
    print(f"{MODEL} | {tokens} query tokens | Estimated cost: ${cost:.8f} USD")
    for rank, hit in enumerate(hits, 1):
        print(f"\n#{rank} | cosine {hit.score:.4f} | {hit.source} | PDF page {hit.page}")
        print(f"Chunk: {hit.chunk_id}")
        print(hit.text)
