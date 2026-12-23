# LangGraph lessons

[Setup and command reference](GUIDE.md#optional-langchain-pipeline)

## LangGraph lesson 1

Use the LangChain environment from the repository root. This exercise runs locally without PDFs or an API key. Use the same currency and units for both amounts.

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.agentic --revenue 120 --operating-income 21 --trace
```

Open [graph.py](src/financial_research_ai/agentic/graph.py) and follow the path `START -> calculate_margin -> END`.

1. Read `FinancialState`. Revenue and operating income are present at the start. The margin is optional because the node has yet to calculate it.
2. Read `calculate_margin`. It returns only the new percentage. Compare the two snapshots to see which fields LangGraph keeps.
3. Read `build_graph`. The edges specify the order. Compiling prepares the graph to run.
4. In [the command entry point](src/financial_research_ai/agentic/__main__.py), compare `invoke` for the final result with `stream` for each state snapshot. Both execute the same graph.

Predict the result before trying revenue 100 and operating income -5. Then remove `--trace` and check whether the answer changes. This fixed workflow introduces state and execution before adding decisions or model calls.

## LangGraph lesson 2

Run this from the repository root with the existing LangChain Chroma index and OPENAI_API_KEY. The question and retrieved passages go to OpenAI and incur charges.

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.agentic ask "How did Toyota's operating income change between FY2025 and FY2026?" --mode hybrid --trace
```

Open [research.py](src/financial_research_ai/agentic/research.py) and follow the fields of ResearchState. At START only question exists. Each node returns a partial update. LangGraph retains the earlier fields.

| Node | Reads | Adds |
| --- | --- | --- |
| retrieve_documents | question | Ordered hits and optional reranking details |
| generate_answer | question and hits | Structured response with passage IDs |
| validate_citations | response and hits | Answer with source filenames and PDF pages |

The graph follows fixed edges in this lesson. If retrieval finds no passages, generation stops. Invalid IDs withhold the draft. Checking IDs does not verify factual support.

Run with --trace to see the node updates locally. Without it, invoke returns the final state directly. Both paths execute the graph once. Try --top-k 2 and predict which fields change. The default is five passages and vector retrieval. Other modes are bm25, hybrid and rerank. Reranking adds a paid model call for multiple candidates. Use --directory to select another compatible index.

## LangGraph lesson 3 — Conditional edges

The previous three-node graph always tried generation after retrieval. The current [research graph](src/financial_research_ai/agentic/research.py) checks evidence first.

```mermaid
flowchart TD
    START --> retrieve_documents --> check_evidence
    check_evidence -->|sufficient| generate_answer --> validate_citations --> END
    check_evidence -->|missing or empty| insufficient_evidence --> END
```

A node updates state. A conditional edge reads state and chooses the next node. Here, check_evidence writes the decision and passage IDs. The Python function route_evidence returns a node name without another API call. The graph only runs the selected branch.

Compare the traces using the same index and retrieval mode.

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.agentic ask "How did Toyota's operating income change between FY2025 and FY2026?" --mode hybrid --max-retries 0 --trace
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.agentic ask "How did Toyota's assumed yen per US dollar rate change between the original FY2026 and FY2027 forecasts?" --mode hybrid --max-retries 0 --trace
```

Both commands use paid API calls. Look for the decision after check_evidence. A comparison requires both periods. Five related passages can still omit one value. An empty search skips the check and goes directly to the insufficient-evidence response.

The check's IDs explain the route. Generation still sees all retrieved passages in their original order, so the final citations can differ. Valid IDs do not prove factual support. The model can misjudge sufficiency, and the generator can still decline. These examples disable retries so you can observe the first decision.

## LangGraph lesson 4 — Query rewriting and retries

Open [research.py](src/financial_research_ai/agentic/research.py). Follow the original question through the loop.

```mermaid
flowchart TD
    START --> retrieve_documents --> check_evidence
    check_evidence -->|sufficient| generate_answer --> validate_citations --> END
    check_evidence -->|retry| rewrite_query
    rewrite_query -->|fresh| retrieve_documents
    rewrite_query -->|repeat| insufficient_evidence
    check_evidence -->|stop| insufficient_evidence --> END
```

The router returns a decision. The ROUTES dictionary maps it to the next node. Changing a destination requires editing only the mapping. After rewriting, a second dictionary routes a fresh query back to retrieval and a repeated query to the stop node.

The original question stays in state for evidence checks and answer generation. The query field changes only the next search. The searches list records actual attempts. Subtract one for the initial search to count retries. New hits are appended by chunk ID, preserving earlier citation numbers.

Compare the same question with and without a retry. Both commands incur API charges.

```powershell
$q = "How did Toyota's assumed yen per US dollar rate change between the original FY2026 and FY2027 forecasts?"
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.agentic ask $q --mode hybrid --max-retries 0 --trace
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.agentic ask $q --mode hybrid --max-retries 1 --trace
```

In one run, the first search missed the earlier rate. The rewrite targeted the FY2025 summary containing the FY2026 forecast. The second search added two unique passages. IDs 7 and 1 together supported the change from 145 to 150 yen per US dollar. Results can vary. Compare the search count, IDs and cost estimates across both traces.

## LangGraph lesson 5 — Workflow and execution paths

Open the [compiled workflow](WORKFLOW.md) beside the [recorded examples](EXECUTION_PATHS.md). The workflow shows every configured transition. A path shows one completed run in order.

In [visualize.py](src/financial_research_ai/agentic/visualize.py), `graph.get_graph().draw_mermaid()` reads the compiled nodes and edges. It produces text that a Mermaid viewer renders. Solid arrows are fixed transitions. Dashed arrows show decisions from the routing dictionaries. Compiling the graph never executes the research nodes.

In [research.py](src/financial_research_ai/agentic/research.py), `run_graph` listens to the same stream for both tracing and path export. Each update identifies the node that just ran. The values stream supplies the final state. The exporter looks up the edge between consecutive visits in the compiled graph and numbers each visit separately. This works because this workflow runs one node at a time.

Follow the retry example. The first check takes retry, the rewrite takes fresh, and the second check takes sufficient. The diagram shows two visits to retrieve_documents. Compare the repeated-query example to see why it has only one search.

Use the [export commands](GUIDE.md#export-the-workflow) to generate a new snapshot after changing the graph. The saved Markdown does not update automatically.
