"""Persist conversation turns separately from per-question retrieval and tool state."""

import re
import sqlite3
from pathlib import Path
from typing import NotRequired, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .guardrails import check_question, screen

DATABASE = Path(".checkpoints/conversations.sqlite3")
RECENT_TURNS = 3


class Conversation(TypedDict):
    question: str
    recent: NotRequired[list[dict[str, str]]]
    turn: NotRequired[int]


def thread_config(thread_id):
    screen(thread_id, limit=64)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", thread_id):
        raise ValueError("Use a thread ID of 1-64 letters, digits, dots, underscores or hyphens, starting with a letter or digit.")
    return {"configurable": {"thread_id": thread_id}}


def conversation_graph(saver, answer):
    # The inner agent runs with clean state. Only the outer graph is checkpointed.
    def run_turn(state: Conversation):
        recent = state.get("recent", [])
        exchange = answer(state["question"], recent)
        return {"recent": [*recent, exchange][-RECENT_TURNS:], "turn": state.get("turn", 0) + 1}

    graph = StateGraph(Conversation)
    graph.add_node("run_turn", run_turn)
    graph.add_edge(START, "run_turn")
    graph.add_edge("run_turn", END)
    return graph.compile(checkpointer=saver)


def ask_thread(graph, question, thread_id, trace=False, path_output=None, database=DATABASE, *, monitor=None):
    from .research import run_graph

    check_question(question)
    config = thread_config(thread_id)
    result = {}

    def answer(prompt, recent):
        if trace:
            print(f"Thread {thread_id} | {len(recent)} previous exchanges in context")
        result.update(run_graph(graph, prompt, trace, path_output, recent=recent, monitor=monitor))
        # Keep the clarification with the original question for future follow-ups.
        details = "".join("\nClarification: " + text for text in result.get("clarifications", []))
        screen(result["answer"])
        return {"question": prompt + details, "answer": result["answer"]}

    try:
        database.parent.mkdir(parents=True, exist_ok=True)
        with SqliteSaver.from_conn_string(str(database)) as saver:
            conversation = conversation_graph(saver, answer)
            if graph.checkpointer:
                # Keep the interactive agent outside the SQLite graph so its temporary
                # checkpoints and report chunks never enter conversation storage.
                recent = conversation.get_state(config).values.get("recent", [])
                exchange = answer(question, recent)
                if result.get("stopped"):
                    return result
                conversation = conversation_graph(saver, lambda *_: exchange)
            conversation.invoke({"question": question}, config=config)
    except sqlite3.Error as exc:
        raise ValueError("Cannot save or load the SQLite conversation. Check the database path and permissions.") from exc
    return result


def history(thread_id, database=DATABASE):
    """Read completed turns in order. Input and failed checkpoints are excluded."""
    config = thread_config(thread_id)
    if not database.is_file():
        return []
    try:
        with SqliteSaver.from_conn_string(str(database)) as saver:
            snapshots = saver.list(config)
            turns = {}
            for snapshot in snapshots:
                values = snapshot.checkpoint["channel_values"]
                if values.get("turn") and values.get("recent"):
                    turns.setdefault(values["turn"], values["recent"][-1])
            return [turns[n] for n in sorted(turns)]
    except sqlite3.Error as exc:
        raise ValueError("Cannot read the SQLite conversation.") from exc
