"""Cited answers over the existing LangChain Chroma collection."""

import json
from pathlib import Path
from types import SimpleNamespace

from chromadb.errors import ChromaError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langsmith import tracing_context
from openai import APIError

from ..ask import FORMAT, INSTRUCTIONS, MODEL, render_answer
from ..embeddings import PRICE_PER_MILLION
from ..pricing import estimate_usd
from ..search import Hit
from .models import openai_models
from .retriever import existing_store, search
from .splitter import token_count


def retrieval_chain(store, embeddings, k):
    def retrieve(question):
        pairs, _ = search(store, embeddings, question, k)
        hits = [Hit(score, doc.id, doc.metadata["source"], doc.metadata["page"], doc.page_content)
                for doc, score in pairs]
        if not hits:
            raise ValueError("No passages retrieved. No answer generated.")
        return {"question": question, "hits": hits}

    return RunnableLambda(retrieve)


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


def build_ask_chain(store, embeddings, chat, k):
    return retrieval_chain(store, embeddings, k) | generation_chain(chat)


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


def show_usage(question, message):
    tokens = token_count(question)
    embedding = tokens * PRICE_PER_MILLION / 1_000_000
    print(f"Embedding: {tokens} tokens | Estimated ${embedding:.8f} USD")
    cost = generation_cost(message)
    if message.usage_metadata:
        counts = SimpleNamespace(**message.usage_metadata)
        print(f"{MODEL} | {counts.input_tokens} input, {counts.output_tokens} output")
        if cost is not None:
            print(f"Estimated generation: ${cost:.8f} USD | Estimated total: ${cost + embedding:.8f} USD")
            return
    print("Estimated total unavailable.")


def show_ask(directory: Path, question: str, k: int):
    question = question.strip()
    if not question or k < 1:
        raise ValueError("Provide a nonempty question and positive --top-k.")
    try:
        with tracing_context(enabled=False):
            embeddings, chat = openai_models()
            store, count = existing_store(directory, embeddings)
            state = build_ask_chain(store, embeddings, chat, min(k, count)).invoke(question)
    except APIError as exc:
        raise ValueError(f"OpenAI request failed ({type(exc).__name__}, HTTP "
                         f"{getattr(exc, 'status_code', 'unavailable')}).") from None
    except ChromaError as exc:
        raise ValueError(f"Chroma retrieval failed ({type(exc).__name__}). Check --directory.") from None
    print(f"Retrieved {len(state['hits'])} passages")
    show_usage(question, state["response"])
    print(render_response(state))
