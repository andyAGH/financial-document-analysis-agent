"""Embed report chunks in resumable batches, one SQLite database per dataset."""

import json
import math
import sqlite3
import struct
from contextlib import closing
from decimal import Decimal
from itertools import batched
from pathlib import Path

from openai import OpenAI

MODEL = "text-embedding-3-small"
DIMENSIONS = 1536
VECTOR = struct.Struct(f"<{DIMENSIONS}f")
PRICE_PER_MILLION = Decimal("0.02")


def load_chunks(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("chunks") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty chunks array.")
    chunks = {}
    for row in rows:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip()
            for k in ("source", "chunk_id", "text")
        ) or not isinstance(row.get("page"), int) or row["page"] < 1:
            raise ValueError("Invalid chunk text or citation metadata.")
        if row["chunk_id"] in chunks:
            raise ValueError("Duplicate chunk ID.")
        chunks[row["chunk_id"]] = row
    return chunks


def embed(client: OpenAI, source: Path, database: Path) -> None:
    chunks = load_chunks(source)
    tokens = 0
    with closing(sqlite3.connect(database)) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                chunk_id TEXT PRIMARY KEY, model TEXT NOT NULL,
                source TEXT NOT NULL, page INTEGER NOT NULL,
                chunk_json TEXT NOT NULL, vector BLOB NOT NULL
            )
        """)
        pending = chunks.copy()
        for key, model, raw, size in db.execute(
            "SELECT chunk_id, model, chunk_json, length(vector) FROM embeddings"
        ):
            if (key not in chunks or model != MODEL or json.loads(raw) != chunks[key]
                    or size != VECTOR.size):
                raise ValueError("Database differs from these chunks. Choose a new --db file.")
            del pending[key]

        print(f"{MODEL} | {len(chunks)} chunks | {len(chunks)-len(pending)} cached")
        for batch in batched(pending.values(), 32):
            result = client.embeddings.create(
                model=MODEL, input=[row["text"] for row in batch], encoding_format="float"
            )
            tokens += result.usage.total_tokens
            cost = tokens * PRICE_PER_MILLION / 1_000_000
            print(f"Run so far: {tokens} tokens, estimated ${cost:.8f} USD", flush=True)
            items = sorted(result.data, key=lambda item: item.index)
            if [item.index for item in items] != list(range(len(batch))):
                raise ValueError("Unexpected embedding indices. Batch not saved.")
            with db:
                for row, item in zip(batch, items, strict=True):
                    vector = item.embedding
                    if len(vector) != DIMENSIONS or not all(map(math.isfinite, vector)):
                        raise ValueError("Invalid embedding. Batch not saved.")
                    db.execute("INSERT INTO embeddings VALUES (?, ?, ?, ?, ?, ?)", (
                        row["chunk_id"], MODEL, row["source"], row["page"],
                        json.dumps(row, ensure_ascii=False), VECTOR.pack(*vector),
                    ))
        print(f"Ready: {len(chunks)} x {DIMENSIONS} in {database}")
