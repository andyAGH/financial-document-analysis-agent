"""Offline workflow export and ordered paths for the sequential research graph."""

from pathlib import Path

from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START


def workflow_mermaid(use_tools=False, autonomous=False, human_review=False):
    from .research import build_research_graph

    # Compilation binds the chains but never invokes retrieval or a model.
    def offline(*args, **kwargs):
        raise RuntimeError("Diagram export cannot execute a model.")

    if autonomous:
        from .autonomous import build_agent_graph
        return build_agent_graph(None, None, human_review=human_review).get_graph().draw_mermaid()
    graph = build_research_graph(None, None, RunnableLambda(offline), use_tools=use_tools)
    return graph.get_graph().draw_mermaid()


def execution_mermaid(graph, visited):
    """Give each visit its own ID so a loop shows up in chronological order."""
    edges = {(e.source, e.target): e for e in graph.get_graph().edges}
    labels = {START: "START", END: "END"}
    lines = ["flowchart TD"]
    for i, node in enumerate(visited):
        label = labels.get(node, node)
        lines.append(f'    step{i}["{i + 1}. {label}"]')
        if i:
            edge = edges[visited[i - 1], node]
            arrow = f"-. {edge.data} .->" if edge.conditional else "-->"
            lines.append(f"    step{i-1} {arrow} step{i}")
    return "\n".join(lines)


def check_output(path: Path):
    if path.suffix.lower() not in {".md", ".mmd"}:
        raise ValueError("Choose a .md or .mmd file.")
    if path.exists() or not path.parent.is_dir():
        raise ValueError("Choose a new filename in an existing directory.")


def save_diagram(path, mermaid, title):
    check_output(path)
    text = mermaid.rstrip() + "\n"
    if path.suffix.lower() == ".md":
        text = f"# {title}\n\n```mermaid\n{text}```\n"
    with path.open("x", encoding="utf-8") as output:
        output.write(text)
    print(f"Saved {path}")


def show_graph(output=None, use_tools=False, autonomous=False, human_review=False):
    mermaid = workflow_mermaid(use_tools, autonomous, human_review)
    if output is None:
        print(mermaid)
    else:
        save_diagram(output, mermaid, "Financial Document Analysis Agent workflow")
