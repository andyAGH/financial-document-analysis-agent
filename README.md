# Financial Document Analysis Agent

[GitHub repository](https://github.com/andyAGH/financial-document-analysis-agent) · [Quick start](#run-either-pipeline) | [Documentation](#documentation)

Search financial PDFs, calculate ratios and check answers against cited pages. Compare two retrieval pipelines or use a LangGraph agent to choose when to search, calculate and finish.

## CLI demo

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.agentic ask "Calculate Toyota's FY2026 consolidated operating margin. Use operating income and sales revenues in billion yen from the financial summary. Show both figures and cite the PDF pages." --autonomous --mcp --mode hybrid --trace
```

![MCP hybrid search retrieves five passages and calculates Toyota's FY2026 operating margin of 7.43%, citing PDF page 6.](docs/assets/cli-trace-14a2e97.gif)

Terminal replay reconstructed from a real [MCP and hybrid search run](GUIDE.md#autonomous-agent-with-mcp). The agent divided operating income of ¥3,766.2 billion by sales revenues of ¥50,684.9 billion and checked both figures against page 6 of Toyota's FY2026 financial summary. Tool call IDs are redacted. Playback timing is illustrative.

## Documentation

| Reference | What you will find |
|---|---|
| [Command guide](GUIDE.md) | Installation, commands, guardrails and offline tests |
| [LangGraph workflow](WORKFLOW.md) | Compiled graphs, MCP tool execution and human review |
| [Execution paths](EXECUTION_PATHS.md) | Example runs with retries, tool calls and stop conditions |
| [LangGraph lessons](LESSONS.md) | Developer walkthroughs of agent loops, context selection and memory |
| [Benchmark results](eval/RESULTS.md) | Retrieval quality, answer accuracy and latency across six configurations |

## How it works

The autonomous LangGraph agent searches the LangChain index directly or through a local Model Context Protocol (MCP) server. Each planning turn includes the current question. A thread ID adds up to three previous exchanges from SQLite.

```mermaid
flowchart TD
    Start([START]) --> Input[Screen question and thread ID]
    Input -->|Pass| Q[Current user question]
    Input -->|Blocked| Block[Stop without displaying a draft]
    Block --> Done([END])
    Q --> Thread{Thread ID supplied?}
    Thread -->|Yes| Load[Load up to three previous exchanges]
    DB[(SQLite checkpoints)] -.-> Load
    Thread -->|No| Build[Build GPT request]
    Load --> Build
    Q -. Original question .-> Build
    Rules[System instructions and remaining budget] -.-> Build
    Schemas[Enabled tool schemas] -.-> Build
    Build --> Agent[GPT agent]
    Agent -->|Tool request| Check{Check request and limits}
    Check -->|Within budget| Tools[LangGraph ToolNode]
    Check -->|Eligible extension| Approval{Human approves extra action?}
    Approval -->|Approve| Tools
    Approval -->|Decline| Cancel[Cancel without saving a turn]
    Tools -->|Review enabled| Clarify[ask_human]
    Clarify -->|Reply| Result[ToolMessage]
    Clarify -->|Cancel| Cancel
    Cancel --> Done
    Tools -->|Search or ratio| Route{MCP enabled?}
    Route -->|No| Local[Run local Python tool]
    Route -->|Yes| Client[MCP client over STDIO]
    Client --> Server[Local MCP server]
    Server --> Remote[Search BM25 or hybrid, or calculate ratio]
    Remote --> Verify{Valid structured result?}
    Verify -->|No| Block
    Verify -->|Yes| Result
    Local -->|Search| Search[Vector, BM25, hybrid or rerank]
    Search --> Screen{Passage safety checks}
    Screen -->|Blocked| Block
    Screen -->|Pass| Rank[Optional GPT reranking]
    Rank --> Result
    Local -->|Calculate| Math[Python decimal arithmetic]
    Math --> Result
    Result --> Observe[Keep full results in current state]
    Observe --> Context[Filter older search results for the next call]
    Context --> Build
    Agent -->|Finish| Validate[Validate citations and calculation references]
    Validate -->|Invalid references or figures| Block
    Validate -->|Report claims| Review[Check each claim against cited passages]
    Validate -->|No report claims| Answer[Final answer]
    Review -->|All supported| Answer
    Review -->|Unsupported or inconclusive| Stop
    Check -->|Repeat or hard stop| Stop[Withhold answer and report the reason]
    Stop -->|Review enabled| Done
    Stop -->|Standard run| Persist{Thread ID supplied?}
    Answer --> Persist
    Persist -->|Yes| Save[Save question and response]
    Save -.-> DB
    Save --> Done
    Persist -->|No| Done
```

The diagram follows one question from start to finish. See [WORKFLOW.md](WORKFLOW.md) for the [MCP tool boundary](WORKFLOW.md#mcp-tool-execution), individual graphs and [execution paths](EXECUTION_PATHS.md) for example runs.

Both pipelines support keyword search (BM25), semantic search and hybrid search. Hybrid search combines keyword and semantic rankings. An optional GPT step reads the shortlist and reorders it before answering.

### Answer verification

Python checks citation IDs and calculator references. For autonomous answers with report claims, one additional paid GPT call checks each claim against its cited evidence. The agent withholds the draft unless every verdict is supported. Inspect the source pages before relying on a figure. [Guardrail coverage and limits](GUIDE.md#agent-guardrails)

## Run either pipeline

Use PowerShell from the repository root with Python 3.14. Place the two public Toyota financial summaries in `reports/` under the filenames below. The PDFs are not bundled. Set `OPENAI_API_KEY` in your environment. Embedding, answering and evaluation send data to OpenAI and incur charges.

```powershell
$pdfs = @("reports/toyota_2025_4q_summary_en.pdf", "reports/toyota_2026_4q_summary_en.pdf")
$q = "How much less cash did Toyota use for investing activities in FY2026 than in FY2025?"
```

### Python with OpenAI SDK and SQLite

```powershell
py -3.14 -m venv .venv
$sdk = ".\.venv\Scripts\python.exe"
& $sdk -m pip install -e .
& $sdk -m financial_research_ai chunk @pdfs --output reports/toyota_chunks.json
& $sdk -m financial_research_ai embed reports/toyota_chunks.json
& $sdk -m financial_research_ai ask $q --mode hybrid
```

### LangChain with ChromaDB

```powershell
py -3.14 -m venv .venv-langchain
$lc = ".\.venv-langchain\Scripts\python.exe"
& $lc -m pip install -e ".[langchain]"
& $lc -m financial_research_ai.langchain_rag embed @pdfs
& $lc -m financial_research_ai.langchain_rag ask $q --mode hybrid
```

Build each index once. For subsequent questions, change `$q` and repeat the `ask` line. Replace `ask` with `search` to inspect the passages. Both pipelines support `vector`, `bm25`, `hybrid` and `rerank`.

### LangGraph research modes

Use the LangChain setup above. Choose one workflow for `agentic ask`.

| Flag | How the workflow chooses the next step |
|---|---|
| Default | Search, check evidence and retry if needed |
| `--use-tools` | GPT requests a tool. Python routes verified margin inputs to the calculator. |
| `--autonomous` | GPT receives earlier tool results and can search, calculate or finish each turn. |

```powershell
$margin = "Calculate Toyota's FY2026 consolidated operating margin from operating income and sales revenues."
& $lc -m financial_research_ai.agentic ask $margin --mode hybrid --autonomous --trace
& $lc -m financial_research_ai.agentic graph --autonomous
```

The question uses paid API calls. The diagram runs offline. The agent can make up to five tool calls, including two searches by default.

### Optional human review

Add [`--human-review`](GUIDE.md#human-review) to let GPT ask for missing details. Python checks the execution limits independently. Only the separate approval prompt can authorise one extra action per question. Press Enter to decline.

```powershell
& $lc -m financial_research_ai.agentic ask "What were Toyota's sales revenues for the year I have in mind?" --autonomous --human-review --mode hybrid --trace
```

Answer a clarification with a fiscal year such as `FY2026`. Keep the terminal open while paused. Completed turns can persist in SQLite, while a pending decision lives only in memory.

### Context and conversation memory

- **Within a question**, GPT sees each new search in full. Later calls can use shorter excerpts while Python retains the original passages for citation checks. [Compare context settings](GUIDE.md#compare-autonomous-context-settings).
- **Across questions**, add `--thread-id` to save a conversation in SQLite. GPT receives up to three previous exchanges on each call. Omit the flag for a standalone question.

```powershell
& $lc -m financial_research_ai.agentic ask $margin --autonomous --mode hybrid --thread-id toyota
& $lc -m financial_research_ai.agentic ask "What about the previous year?" --autonomous --mode hybrid --thread-id toyota
& $lc -m financial_research_ai.agentic history --thread-id toyota
```

Run from the same directory after restarting Python. The history command works offline. [Storage and privacy details](GUIDE.md#persistent-conversations).

## MCP tools

The [standalone client](GUIDE.md#local-mcp-client) can search reports with BM25 and calculate ratios offline. [Agent mode](GUIDE.md#autonomous-agent-with-mcp) uses GPT for planning and claim review. Add `--mode hybrid` for paid query embeddings.

```powershell
& $lc -m financial_research_ai.agentic ask $margin --autonomous --mcp --trace
```

## Agent evaluation

[Local and MCP tools](GUIDE.md#compare-local-and-mcp-workflows) matched across 18 scripted scenarios on the same BM25 index. [Comparison results and limitations](eval/RESULTS.md#local-and-mcp-comparison)

**11/11 scenarios passed** in [one live evaluation](eval/RESULTS.md#live-agent-results) with fixed synthetic passages. Nine scenarios used GPT and two were blocked locally. Mean time was 3.98 seconds per case, including both local blocks.

[Run the agent checks and compare baselines](GUIDE.md#agent-evaluation-and-regression-testing) or [trace a question with LangSmith](GUIDE.md#optional-langsmith-tracing).

## Evaluation summary

The benchmark covers the SDK and LangChain pipelines. It excludes all three LangGraph modes.

**SDK hybrid answered all 13 answerable questions correctly** and averaged 2.65 seconds per response. Reranking improved retrieval recall for both pipelines but added no correct answers over hybrid in this run.

| Pipeline | Mode | Correct | Recall@5 | Mean time |
|---|---|---:|---:|---:|
| SDK | Vector | 12/13 | 85.7% | 2.65 s |
| SDK | Hybrid | 13/13 | 84.5% | 2.65 s |
| SDK | Rerank | 13/13 | 85.7% | 7.44 s |
| LangChain | Vector | 10/13 | 81.3% | 2.69 s |
| LangChain | Hybrid | 12/13 | 78.8% | 2.48 s |
| LangChain | Rerank | 12/13 | 86.4% | 7.05 s |

All six configurations declined the three unanswerable questions. GPT graded the answers once. Recall@5 measures the share of labeled pages found in the first five passages.

With both indexes built, compare the pipelines in hybrid mode using one command.

```powershell
& $lc -m financial_research_ai.langchain_rag evaluate --mode hybrid --top-k 5
```

[Run all six configurations](GUIDE.md#full-comparison-across-six-configurations)
