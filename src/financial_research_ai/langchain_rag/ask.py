"""Cited answers over the existing LangChain Chroma collection."""

import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

from chromadb.errors import ChromaError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langsmith import tracing_context
from openai import APIError

from ..ask import FORMAT, INSTRUCTIONS, MODEL, render_answer
from ..embeddings import PRICE_PER_MILLION
from ..pricing import estimate_usd
from ..rerank import FORMAT as RANK_FORMAT, RANK_INSTRUCTIONS, Retrieval, reorder
from ..search import Hit
from .models import openai_models
from .retriever import existing_store, search
from .splitter import token_count


def rerank_chain(chat, k):
    """Rank a fixed list of passage IDs without generating an answer."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", RANK_INSTRUCTIONS), ("human", "{payload}"),
    ])
    rank = prompt | chat.bind(text={"format": RANK_FORMAT}, max_output_tokens=1200)

    def rerank(state):
        hits = state["hits"]
        ids = tuple(h.chunk_id for h in hits)
        result = Retrieval(hits, token_count(state["question"].strip()), ids)
        if len(hits) > 1:
            passages = [{"id": i, "source": h.source, "page": h.page, "text": h.text}
                        for i, h in enumerate(hits, 1)]
            payload = {"question": state["question"], "passages": passages}
            start = perf_counter()
            message = rank.invoke({"payload": json.dumps(payload, ensure_ascii=False)})
            if message.response_metadata.get("status", "completed") != "completed":
                raise ValueError("Reranking incomplete. No ranking returned.")
            try:
                data = json.loads(message.text)
            except json.JSONDecodeError:
                raise ValueError("Invalid reranking response. No ranking returned.") from None
            result.hits = reorder(hits, data)[:k]
            result.rerank_seconds = perf_counter() - start
            result.rerank_cost = generation_cost(message)
        return {**state, "hits": result.hits, "ranking": result}

    return RunnableLambda(rerank)


def retrieval_chain(store, embeddings, k, mode="vector", *, allow_empty=False, chat=None, check_passages=None):
    reranking = mode == "rerank"
    if reranking and (chat is None or not 1 <= k <= 20):
        raise ValueError("Reranking requires a chat model and K between 1 and 20.")

    def retrieve(question):
        pairs, _ = search(store, embeddings, question, k,
                          mode="hybrid" if reranking else mode, shortlist=reranking)
        hits = [Hit(score, doc.id, doc.metadata["source"], doc.metadata["page"], doc.page_content)
                for doc, score in pairs]
        # Screening must precede the optional paid reranker.
        if check_passages is not None:
            check_passages(hits)
        if not hits and not allow_empty:
            raise ValueError("No passages retrieved. No answer generated.")
        return {"question": question, "hits": hits}

    chain = RunnableLambda(retrieve)
    return chain | rerank_chain(chat, k) if reranking else chain


def generation_chain(chat):
    def augment(state):
        passages = [{"id": i, "source": h.source, "page": h.page, "text": h.text}
                    for i, h in enumerate(state["hits"], 1)]
        return {"question": state["question"], "context": json.dumps(passages, ensure_ascii=False)}

    prompt = ChatPromptTemplate.from_messages([
        ("system", INSTRUCTIONS),
        ("human", "Question: {question}\nPassages: {context}"),
    ])
    generate = RunnableLambda(augment) | prompt | chat.bind(text={"format": FORMAT})
    # Keep the original hits for citation validation without repeating retrieval.
    return RunnablePassthrough.assign(response=generate)


def build_ask_chain(store, embeddings, chat, k, mode="vector"):
    return retrieval_chain(store, embeddings, k, mode, chat=chat) | generation_chain(chat)


def render_response(state):
    message = state["response"]
    if message.response_metadata.get("status", "completed") != "completed":
        raise ValueError("Incomplete answer. Try a narrower question.")
    try:
        return render_answer(json.loads(message.text), state["hits"])
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        raise ValueError("Invalid structured answer. Answer withheld.") from None


def generation_cost(message):
    usage = message.usage_metadata
    if usage:
        details = usage.get("input_token_details") or {}
        counts = SimpleNamespace(input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                                 input_tokens_details=SimpleNamespace(
                                     cached_tokens=details.get("cache_read", 0),
                                     cache_write_tokens=details.get("cache_creation", 0)))
        return estimate_usd(MODEL, counts)
    return None


def show_usage(question, message, mode="vector", ranking=None, assessment=None):
    tokens = 0 if mode == "bm25" else token_count(question)
    embedding = tokens * PRICE_PER_MILLION / 1_000_000
    print(f"Embedding: {tokens} tokens | Estimated ${embedding:.8f} USD")
    if ranking is not None:
        print(f"Reranking: {len(ranking.candidates)} candidates | {ranking.rerank_seconds:.3f}s")
        if ranking.rerank_cost is not None:
            print(f"Estimated reranking: ${ranking.rerank_cost:.8f} USD")
        embedding = ranking.cost
    if assessment is not None:
        check_cost = generation_cost(assessment)
        if check_cost is not None:
            print(f"Estimated evidence check: ${check_cost:.8f} USD")
        embedding = embedding + check_cost if embedding is not None and check_cost is not None else None
    if message is None:
        print("Answer generation skipped.")
        print(f"Estimated total: ${embedding:.8f} USD" if embedding is not None else "Estimated total unavailable.")
        return
    cost = generation_cost(message)
    if message.usage_metadata:
        counts = SimpleNamespace(**message.usage_metadata)
        print(f"{MODEL} | {counts.input_tokens} input, {counts.output_tokens} output")
        if cost is not None and embedding is not None:
            print(f"Estimated generation: ${cost:.8f} USD | Estimated total: ${cost + embedding:.8f} USD")
            return
    print("Estimated total unavailable.")


def show_ask(directory: Path, question: str, k: int, mode="vector", *, search_only=False):
    question = question.strip()
    if not question or k < 1:
        raise ValueError("Provide a nonempty question and positive --top-k.")
    try:
        with tracing_context(enabled=False):
            embeddings, chat = openai_models()
            store, count = existing_store(directory, embeddings)
            if search_only:
                chain = retrieval_chain(store, embeddings, min(k, count), mode, chat=chat)
                result = chain.invoke(question)["ranking"]
                print(result.describe())
                for rank, hit in enumerate(result.hits, 1):
                    print(f"#{rank} | initial RRF {hit.score:.6f} | {hit.source} | PDF page {hit.page}")
                    print(f"Chunk: {hit.chunk_id}")
                    print(hit.text)
                return
            state = build_ask_chain(store, embeddings, chat, min(k, count), mode).invoke(question)
    except APIError as exc:
        raise ValueError(f"OpenAI request failed ({type(exc).__name__}, HTTP "
                         f"{getattr(exc, 'status_code', 'unavailable')}).") from None
    except ChromaError as exc:
        raise ValueError(f"Chroma retrieval failed ({type(exc).__name__}). Check --directory.") from None
    print(f"Retrieved {len(state['hits'])} passages")
    show_usage(question, state["response"], mode, state.get("ranking"))
    print(render_response(state))
