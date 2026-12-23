"""Index page-linked LangChain Documents directly in persistent Chroma."""

from itertools import batched
from pathlib import Path

from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from ..embeddings import PRICE_PER_MILLION
from .loader import load_pages
from .models import EMBEDDING_MODEL, embedding_model
from .splitter import split_pages, token_count

DIRECTORY = Path(".chroma/toyota_words")
COLLECTION = "toyota_words_v1"


def open_store(directory: Path, embeddings) -> Chroma:
    return Chroma(
        collection_name=COLLECTION,
        persist_directory=str(directory.resolve()),
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
        client_settings=Settings(anonymized_telemetry=False),
    )


def prepare(paths: list[Path]) -> dict[str, Document]:
    if len({p.name.casefold() for p in paths}) != len(paths):
        raise ValueError("Use distinct report filenames.")
    docs = {}
    for path in paths:
        chunks = split_pages(load_pages(path), "words")
        if not chunks:
            raise ValueError(f"No text found in {path.name}.")
        for chunk in chunks:
            meta = chunk.metadata
            key = f"{path.name}:p{meta['page']}:s{meta['start_index']}"
            if key in docs:
                raise ValueError("Duplicate chunk location.")
            meta.update(chunk_id=key, model=EMBEDDING_MODEL)
            docs[key] = chunk
        print(f"{path.name}: {len(chunks)} chunks", flush=True)
    return docs


def index_documents(store: Chroma, docs: dict[str, Document]) -> int:
    saved = store.get(include=["documents", "metadatas"])
    pending = docs.copy()
    for key, text, meta in zip(saved["ids"], saved["documents"] or [],
                               saved["metadatas"] or [], strict=True):
        doc = pending.pop(key, None)
        if doc is None or doc.page_content != text or doc.metadata != meta:
            raise ValueError("Collection differs from these documents. Choose a new --directory.")
    tokens = sum(token_count(doc.page_content) for doc in pending.values())
    cost = tokens * PRICE_PER_MILLION / 1_000_000
    print(f"Cached: {len(docs)-len(pending)} | New: {len(pending)} | "
          f"Estimated input: {tokens} tokens, ${cost:.8f} USD", flush=True)
    for keys in batched(pending, 32):
        # Chroma calls the configured OpenAIEmbeddings.embed_documents once per batch.
        store.add_documents([pending[key] for key in keys], ids=list(keys))
        print(f"Saved batch of {len(keys)}", flush=True)
    if set(store.get(include=[])["ids"]) != set(docs):
        raise ValueError("Incomplete index. Rerun with the same inputs to resume.")
    return len(pending)


def embed_reports(paths: list[Path], directory: Path) -> None:
    from openai import APIError

    docs = prepare(paths)
    try:
        store = open_store(directory, embedding_model())
        index_documents(store, docs)
    except APIError as exc:
        raise ValueError(f"Embedding request failed ({type(exc).__name__}). "
                         "Check key permissions and quota, then resume.") from None
    print(f"Ready: {len(docs)} documents in {directory} / {COLLECTION}")
