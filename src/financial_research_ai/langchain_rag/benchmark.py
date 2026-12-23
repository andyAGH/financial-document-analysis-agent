"""Paired comparison on distinct labeled pages within the first k chunks."""

import json
import os
import sqlite3
from contextlib import closing
from time import perf_counter

from chromadb.errors import ChromaError
from langsmith import tracing_context
from openai import APIError, OpenAI

from ..ask import MODEL, generate
from ..embeddings import PRICE_PER_MILLION
from ..evaluation import (load_cases, response_cost, retrieval_metrics, score_answer,
                          summarize)
from ..rerank import retrieve
from .ask import generation_chain, generation_cost, render_response, retrieval_chain
from .models import EMBEDDING_MODEL, openai_models
from .splitter import token_count
from .vectorstore import DIRECTORY
from .retriever import existing_store


def page_metrics(pages, gold):
    # Preserve chunk ranks and the precision denominator, but credit a page once.
    ranked = [page if page not in pages[:i] else None for i, page in enumerate(pages)]
    return retrieval_metrics(ranked, gold)


def labels(database, store, cases):
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        index = {key: (source, page) for key, source, page in db.execute(
            "SELECT chunk_id, source, page FROM embeddings")}
    metadata = store.get(include=["metadatas"])["metadatas"]
    if set(index.values()) != {(m["source"], m["page"]) for m in metadata}:
        raise ValueError("The indexes cover different PDF pages. Check the input reports.")
    return [sorted({index[key] for key in case["relevant"]}) for case in cases]


def measure(name, client, args, case, gold, retrieval, generation):
    question = case["question"]
    start = perf_counter()
    if name == "sdk":
        result = retrieve(client, args.db, question, args.top_k, args.mode)
        hits, cost = result.hits, result.cost
    else:
        state = retrieval.invoke(question)
        hits = state["hits"]
        tokens = 0 if args.mode == "bm25" else token_count(question.strip())
        cost = tokens * PRICE_PER_MILLION / 1_000_000
        if args.mode == "rerank":
            result = state["ranking"]
            cost = result.cost
    elapsed = perf_counter() - start
    if not args.retrieval_only:
        if not hits:
            answer, rendered, fee = {"statements": []}, "No matching passages.", 0
        elif name == "sdk":
            response, answer, rendered = generate(client, question, hits)
            fee = response_cost(response)
        else:
            state = generation.invoke(state)
            rendered = render_response(state)
            answer = json.loads(state["response"].text)
            fee = generation_cost(state["response"])
        cost = cost + fee if cost is not None and fee is not None else None
    duration = perf_counter() - start
    pages = [(h.source, h.page) for h in hits]
    row = {"question": question, "reference": case["reference"], "gold_pages": gold,
           "pages": pages, "retrieved": [h.chunk_id for h in hits],
           "metrics": page_metrics(pages, gold), "retrieval_seconds": elapsed,
           "app_seconds": duration, "app_usd": float(cost) if cost is not None else None,
           "judge_usd": 0}
    if args.mode == "rerank":
        row.update(candidates=result.candidates, rerank_seconds=result.rerank_seconds,
                   rerank_usd=float(result.rerank_cost) if result.rerank_cost is not None else None)
    if args.retrieval_only:
        return row
    row["answer"] = rendered
    return score_answer(client, case, answer, hits, row)


def run(args):
    cases = load_cases(args.cases, args.db)
    if args.mode == "bm25" and args.retrieval_only:
        client = embeddings = chat = None
    else:
        embeddings, chat = openai_models()
        client = OpenAI(max_retries=0)
    store, count = existing_store(args.directory or DIRECTORY, embeddings)
    gold = labels(args.db, store, cases)
    retrieval = retrieval_chain(store, embeddings, min(args.top_k, count), args.mode,
                                allow_empty=True, chat=chat)
    generation = None if args.retrieval_only else generation_chain(chat)
    results = {"sdk": [], "langchain": []}
    for i, (case, pages) in enumerate(zip(cases, gold, strict=True)):
        if args.retrieval_only and not pages:
            continue
        print(case["question"], flush=True)
        for name in (list(results) if i % 2 == 0 else list(reversed(results))):
            row = measure(name, client, args, case, pages, retrieval, generation)
            results[name].append(row)
            print(name, row["metrics"], row.get("reason", ""), flush=True)
    if not results["sdk"]:
        raise ValueError("No labeled retrieval cases.")
    summary = {name: summarize(rows) for name, rows in results.items()}
    for name, metrics in summary.items():
        print(name, json.dumps(metrics), flush=True)
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            json.dump({"top_k": args.top_k, "unit": "distinct pages within top-k chunks",
                       "embedding_model": None if args.mode == "bm25" else EMBEDDING_MODEL,
                       "reranker": MODEL if args.mode == "rerank" else None,
                       "sdk_mode": args.mode, "langchain_mode": args.mode,
                       "answer_and_judge_model": None if args.retrieval_only else MODEL,
                       "summary": summary, "results": results}, file, indent=2, ensure_ascii=False)


def evaluate(args):
    if args.top_k < 1:
        raise ValueError("Use a positive --top-k.")
    if args.output and (args.output.exists() or not args.output.parent.is_dir()):
        raise ValueError("Choose a new output file in an existing directory.")
    if not (args.mode == "bm25" and args.retrieval_only) and not os.getenv("OPENAI_API_KEY", "").strip():
        raise ValueError("Set OPENAI_API_KEY before evaluation.")
    try:
        with tracing_context(enabled=False):
            run(args)
    except (APIError, ChromaError, sqlite3.Error) as exc:
        raise ValueError(f"Evaluation failed ({type(exc).__name__}). Check indexes and API access.") from None
