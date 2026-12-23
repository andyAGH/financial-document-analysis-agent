"""Search Chroma with cosine similarity, local BM25 or reciprocal rank fusion."""

from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.errors import ChromaError
from langchain_chroma import Chroma

from ..embeddings import PRICE_PER_MILLION
from langchain_core.documents import Document
from ..ranking import bm25, fuse, ranked
from ..similarity import cosine_similarity
from .models import EMBEDDING_MODEL, embedding_model
from .splitter import token_count
from .vectorstore import COLLECTION


def existing_store(directory: Path, embeddings):
    if not (directory / "chroma.sqlite3").is_file():
        raise ValueError("Chroma index missing. Run the LangChain embed command first.")
    client = chromadb.PersistentClient(path=str(directory.resolve()),
                                       settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection(COLLECTION)
    count = collection.count()
    if not count:
        raise ValueError("Empty Chroma collection. Run embed first.")
    if (collection.configuration.get("hnsw") or {}).get("space") != "cosine":
        raise ValueError("This command requires a cosine collection.")
    if collection.get(limit=1, include=["metadatas"])["metadatas"][0].get("model") != EMBEDDING_MODEL:
        raise ValueError("Collection uses a different embedding model.")
    store = Chroma(client=client, collection_name=COLLECTION, embedding_function=embeddings,
                   create_collection_if_not_exists=False)
    return store, count


def exact_ids(store, query, k):
    """Diagnostic full scan over the same vectors, independent of the original SQLite index."""
    rows = store.get(include=["embeddings"])
    scores = [(cosine_similarity(query, vector), key)
              for key, vector in zip(rows["ids"], rows["embeddings"], strict=True)]
    return [key for _, key in sorted(scores, key=lambda x: (-x[0], x[1]))[:k]]


def search(store, embeddings, question, k, verify=False, mode="vector", *, shortlist=False):
    if not question.strip() or k < 1:
        raise ValueError("Provide a nonempty question and positive --top-k.")
    if mode not in ("vector", "bm25", "hybrid"):
        raise ValueError("Unknown search mode.")
    if verify and mode != "vector":
        raise ValueError("--verify-exact requires vector search.")
    if mode != "vector":
        rows = store.get(include=["documents", "metadatas"])
        docs = {key: Document(id=key, page_content=text, metadata=meta)
                for key, text, meta in zip(rows["ids"], rows["documents"],
                                           rows["metadatas"], strict=True)}
        scores = bm25(question, {key: doc.page_content for key, doc in docs.items()})
        if mode == "hybrid" and docs:
            depth = min(len(docs), max(10, 2 * k))
            semantic, _ = search(store, embeddings, question, depth)
            scores = fuse([doc.id for doc, _ in semantic], ranked(scores, depth))
            if shortlist:
                k = depth
        return [(docs[key], scores[key]) for key in ranked(scores, k)], None
    query = embeddings.embed_query(question.strip())
    # The Chroma adapter returns distances here. Smaller is closer.
    pairs = store.similarity_search_by_vector_with_relevance_scores(query, k=k)
    hits = [(doc, 1.0 - distance) for doc, distance in pairs]
    return hits, exact_ids(store, query, k) if verify else None


def show_search(directory: Path, question: str, k: int, verify: bool, mode="vector") -> None:
    from openai import APIError

    try:
        embeddings = None if mode == "bm25" else embedding_model()
        store, count = existing_store(directory, embeddings)
        hits, exact = search(store, embeddings, question, min(k, count), verify, mode)
    except APIError as exc:
        raise ValueError(f"Query embedding failed ({type(exc).__name__}). Check API access.") from None
    except ChromaError as exc:
        raise ValueError(f"Cannot query {COLLECTION} ({type(exc).__name__}). Check --directory.") from None

    tokens = 0 if mode == "bm25" else token_count(question.strip())
    cost = tokens * PRICE_PER_MILLION / 1_000_000
    print(f"{COLLECTION} | {count} vectors | {tokens} query tokens | Estimated ${cost:.8f} USD")
    label = {"vector": "cosine", "bm25": "BM25", "hybrid": "RRF"}[mode]
    if not hits:
        print("No matching passages.")
    if exact is not None:
        ids = [doc.id for doc, _ in hits]
        print(f"Exact top-{len(exact)} overlap: {len(set(ids) & set(exact))}/{len(exact)}"
              f" | Identical order: {ids == exact}")
    for rank, (doc, score) in enumerate(hits, 1):
        meta = doc.metadata
        print(f"\n#{rank} | {label} {score:.4f} | {meta['source']} | PDF page {meta['page']}")
        print(f"Chunk: {doc.id}")
        print(doc.page_content)
