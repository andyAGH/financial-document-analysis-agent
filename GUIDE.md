# Financial Document Analysis Agent command guide

[Setup](#getting-started) · [Command reference](#command-reference) · [SDK](#python-sdk) · [LangChain](#langchain) · [LangGraph](#langgraph) · [Evaluation](#evaluation)

## Getting started

Run these commands in PowerShell from the repository root with Python 3.14. Install the environment for the commands you want to use. No activation is required.

### Python SDK environment

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

### Optional LangChain pipeline

This environment also runs LangGraph and the paired benchmark. On Windows ARM64, use x64 Python 3.14 under emulation to match the tested setup.

```powershell
py -3.14 -m venv .venv-langchain
.\.venv-langchain\Scripts\python.exe -m pip install -e ".[langchain]"
```

### PowerShell session

Set these variables once per terminal session. Place the two public Toyota financial summaries in `reports/` using the filenames below. For other reports, replace the PDF paths and question. Use a fresh index for a different collection.

```powershell
$sdk = ".\.venv\Scripts\python.exe"
$lc = ".\.venv-langchain\Scripts\python.exe"
$pdfs = @("reports/toyota_2025_4q_summary_en.pdf", "reports/toyota_2026_4q_summary_en.pdf")
$question = "How did Toyota's operating income change between FY2025 and FY2026?"
```

Set `OPENAI_API_KEY` in your environment before using OpenAI. SDK commands that call OpenAI also accept `--prompt-key` for private entry. Embedding sends report text to OpenAI. Answer generation and reranking send questions and selected passages. Full evaluation also sends reference answers for grading. API charges apply. Keep credentials, PDFs, indexes and exported results out of Git.

## Command reference

| Task | Python SDK | LangChain | LangGraph |
|---|---|---|---|
| Run a sample or check | `analyze` | `check` | `margin` |
| Inspect PDFs | `read` | `preview` | — |
| Prepare or compare chunks | `chunk` | `compare` | — |
| Build an index | `embed` | `embed` | Uses LangChain index |
| Display passages | `search` | `search` | — |
| Generate a cited answer | `ask` | `ask` | `ask` |
| Inspect, plan or run report search | - | - | `tool` |
| Read saved conversations | - | - | `history` |
| Export workflow | - | - | `graph` |
| Run benchmarks | `evaluate` | `evaluate` | — |

Append `--help` to any command for its options.

```powershell
& $sdk -m financial_research_ai --version
& $sdk -m financial_research_ai --help
& $lc -m financial_research_ai.langchain_rag --help
& $lc -m financial_research_ai.agentic ask --help
```

### Search and answer options

Use `--mode` and `--top-k` with `search`, `ask` and `evaluate`. The default is five passages.

| Mode | Use | API usage for retrieval |
|---|---|---|
| `vector` (default) | Find passages by meaning | Question embedding |
| `bm25` | Match keywords and numbers | Local on an existing index |
| `hybrid` | Combine keyword and vector rankings | Question embedding |
| `rerank` | Reorder hybrid candidates with GPT | Question embedding and a ranking call for multiple candidates |

For `rerank`, choose `--top-k` from 1 to 20. At the default of 5, GPT receives up to 10 candidates. The displayed RRF scores are from the initial ranking. Answer generation uses GPT in every retrieval mode.

## Python SDK

### Analyze sample data

Run the built-in synthetic example without PDFs. Use `--model MODEL_ID` to override the model.

```powershell
& $sdk -m financial_research_ai analyze --prompt-key
```

### Read and index PDFs

`read` previews extracted text. Use `--page` for one full PDF page or `--output` to save all pages. Page numbers start at 1. Use text-based PDFs because the reader does not run OCR.

```powershell
& $sdk -m financial_research_ai read $pdfs[0]
& $sdk -m financial_research_ai read $pdfs[0] --page 6
& $sdk -m financial_research_ai read $pdfs[0] --output reports/pages.json
& $sdk -m financial_research_ai chunk @pdfs --size 200 --overlap 30 --output reports/toyota_chunks.json
& $sdk -m financial_research_ai embed reports/toyota_chunks.json
```

The first four commands run locally. Use new filenames for JSON exports. Repeat `embed` to resume an interrupted build. By default the SQLite file uses the input JSON name with a `.sqlite3` extension. For a custom index, pass the same `--db FILE` to `embed`, `search`, `ask` and `evaluate`.

### Search and ask

```powershell
& $sdk -m financial_research_ai search $question --mode bm25
& $sdk -m financial_research_ai search $question --mode vector --top-k 3
& $sdk -m financial_research_ai ask $question --mode hybrid
& $sdk -m financial_research_ai ask $question --mode rerank
```

## LangChain

### Check, preview and index

`check` runs without PDFs or an API key. `preview` and `compare` inspect local PDFs. Use `--budgets` to compare character, word and token splits.

```powershell
& $lc -m financial_research_ai.langchain_rag check
& $lc -m financial_research_ai.langchain_rag preview @pdfs
& $lc -m financial_research_ai.langchain_rag compare @pdfs --page 6
& $lc -m financial_research_ai.langchain_rag compare @pdfs --page 6 --budgets
& $lc -m financial_research_ai.langchain_rag embed @pdfs
```

`embed` stores the collection in `.chroma/toyota_words`. Repeat it to resume. For another collection, use the same `--directory DIR` when indexing, searching, asking and evaluating.

### Search and ask

```powershell
& $lc -m financial_research_ai.langchain_rag search $question --verify-exact
& $lc -m financial_research_ai.langchain_rag search $question --mode bm25
& $lc -m financial_research_ai.langchain_rag search $question --mode hybrid
& $lc -m financial_research_ai.langchain_rag search $question --mode rerank --top-k 5
& $lc -m financial_research_ai.langchain_rag ask $question --mode hybrid
& $lc -m financial_research_ai.langchain_rag ask $question --mode rerank
```

Use `--verify-exact` only with vector search to compare Chroma results with a local full scan.

## LangGraph

Use `$lc` from [PowerShell session](#powershell-session). Index the reports with [LangChain](#check-preview-and-index) before searching.

| Command | Option | Expected behaviour |
|---|---|---|
| `ask` | No workflow flag | Search the index, check evidence and retry if needed |
| `ask` | `--use-tools` | Run the controlled search and calculator workflow |
| `ask` | `--autonomous` | Let GPT select each tool or finish |
| `ask` or `graph` | `--autonomous --human-review` | Run or display the workflow with clarification and budget approval |
| `ask` | `--autonomous --thread-id ID` | Save a conversation or continue it across restarts |
| `ask` | `--autonomous --full-context` | Resend complete search results for this question |
| `history` | `--thread-id ID` | Print completed exchanges offline |
| `graph` | `--use-tools`, `--autonomous` or neither | Export the selected workflow offline |

For `ask`, use `--directory DIR` to select a Chroma index. Add `--trace` to inspect the run. Traces can include queries, report filenames and calculated amounts. Keep them private when working with confidential documents.

### Inspect and run the report search tool

Use the LangChain environment. The first command prints the tool definition without opening a database. The second searches the existing Chroma index with local BM25 and prints JSON passages. Neither command needs an API key.

```powershell
& $lc -m financial_research_ai.agentic tool --schema
& $lc -m financial_research_ai.agentic tool --query "Toyota FY2026 overseas vehicle unit sales" --top-k 2
```

Use `--directory DIR` for a custom Chroma index. The default result limit is five. An empty array means no keyword matches. The separate `ask` command retains its existing behaviour.

### Preview a GPT tool request

Set `OPENAI_API_KEY` and run the following from the project root. This makes one paid GPT call with your question, instructions and the search tool definition. It requires no local index.

```powershell
& $lc -m financial_research_ai.agentic tool --plan "What was Toyota's consolidated operating income in FY2026?"
```

The output shows token usage, estimated cost and either a proposed call or a no-tool message. Planning never executes the search. Use `--query` separately for local execution. Both `--query` and `--execute` accept `--top-k` and `--directory`.

### Execute a GPT-requested report search

Set `OPENAI_API_KEY` and use the existing Chroma index. Run from the repository root in PowerShell.

```powershell
& $lc -m financial_research_ai.agentic tool --execute "How did Toyota's overseas vehicle unit sales change in FY2026?" --top-k 5 --trace
```

The command sends the question and tool definition to OpenAI. If GPT requests a search, the application executes local BM25 once. When passages are found, a second paid call sends the question, tool request and passages to GPT for a cited answer. No tool request or no matches ends the run after planning. The command does not run the LangGraph retry workflow.

Use `--top-k` from 1 to 20 (default 5) and `--directory DIR` for a custom index. Omit `--trace` to hide the query, IDs and passage list. Token usage and estimated cost appear with the answer.

### Export the workflow

Print the [compiled workflow](WORKFLOW.md) or save it locally. No API key, PDF or database is required.

```powershell
& $lc -m financial_research_ai.agentic graph
& $lc -m financial_research_ai.agentic graph --use-tools --output workflow-preview.md
& $lc -m financial_research_ai.agentic graph --output workflow-preview.mmd
```

Use a new filename in an existing folder. Open a Markdown export in a Mermaid-enabled preview or on GitHub. Use the .mmd format for raw Mermaid source.

### Optional LangSmith tracing

Create a LangSmith API key in your workspace. In PowerShell, set it for this session with a masked prompt. Use the endpoint for your workspace if it differs from the SDK default.

```powershell
$lc = ".\.venv-langchain\Scripts\python.exe"
$env:LANGSMITH_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "LangSmith API key" -AsSecureString)).Password
$env:LANGSMITH_PROJECT = "financial-document-analysis-agent"
& $lc -m financial_research_ai.agentic ask "Calculate 21 / 120 as a percentage" --autonomous --langsmith
Remove-Item Env:LANGSMITH_API_KEY
```

Open the project in [LangSmith](https://smith.langchain.com/) and look for `financial.ask` using the printed trace ID. This example needs an OpenAI key and incurs normal model charges. LangSmith usage may also incur charges. Keep keys out of source files.

Add `--langsmith` to any agentic `ask` command. Omit it for local-only tracing. Leave global `LANGSMITH_TRACING` unset. The optional export sends step names, timestamps, retrieval mode, selected counts, known tool names, verification flags and generic failure status plus SDK metadata. It excludes questions, answers, passages, tool arguments, conversation IDs and raw exceptions. Local `--trace` can show sensitive details. An export failure may leave a partial trace.

### Record a question's execution path

```powershell
& $lc -m financial_research_ai.agentic ask $question --mode hybrid --trace --path-output reports/question-path.md
```

The normal ask charges apply. Saving the path adds no API calls. Use `--path-output` with or without `--trace`. The file contains node visits and branch labels only. The terminal trace includes query and source details. See [example paths](EXECUTION_PATHS.md).

### Ask a report question

Use the existing LangChain index. Add `--trace` to display retrieved pages, the evidence decision and the selected route. Omit it for the answer and usage summary.

```powershell
& $lc -m financial_research_ai.agentic ask $question --mode hybrid --trace
& $lc -m financial_research_ai.agentic ask $question --mode rerank --top-k 5
```

Each search returns up to `--top-k` passages. If evidence is missing, the workflow rewrites the query and searches again. It keeps distinct chunks across searches. Set `--max-retries` from 0 to 3 (default 1). Use 0 for a single search. Repeated queries stop the loop. If evidence is still insufficient, the command skips answer generation.

```powershell
& $lc -m financial_research_ai.agentic ask $question --mode hybrid --max-retries 1 --trace
```

Each rewrite and each nonempty evidence check uses GPT. Retries also repeat the selected retrieval mode, including any embedding or reranking charges. The trace shows rewritten queries locally. The final estimate includes all attempts.

### Autonomous report analysis

```powershell
& $lc -m financial_research_ai.agentic graph --autonomous
& $lc -m financial_research_ai.agentic ask "Calculate Toyota's FY2026 consolidated operating margin using operating income and sales revenues from the annual results." --mode hybrid --autonomous --trace --max-retries 1
```

Use `--autonomous` for model-selected actions, `--use-tools` for controlled tool routing, or neither for direct retrieval. Choose one mode per run. The diagram runs offline. The question requires an API key and an existing index for report searches.

The autonomous mode allows up to five tool calls, including at most one initial search plus `--max-retries` extra searches (0 to 3, default 1). Repeated requests always stop execution. Without human review, reaching a limit blocks the next action that would exceed it. Each model turn includes previous tool results and can incur additional token charges. Use `--path-output reports/agent-path.md` to save a new execution diagram.

### Agent guardrails

Checks run automatically. Use `--trace` to see the decision and `Groundedness review estimate` for the extra API cost.

```powershell
& $lc -m financial_research_ai.agentic ask "Calculate Toyota's FY2026 consolidated operating margin from operating income and sales revenues." --autonomous --mode hybrid --trace
& $lc -m unittest discover -s tests -p test_guardrails.py -v
```

The first command uses paid API calls. The second runs offline with synthetic data.

A trace showing `Groundedness review: supported` means the reviewer accepted every cited claim. If it says `withheld`, inspect the [example paths](EXECUTION_PATHS.md#claim-verification) and check the source report. Retry with a specific company, period and metric. A local check can also stop the command before a review takes place.

| Boundary | Behaviour |
|---|---|
| Agent input | Keep questions within 2,000 characters. Avoid credentials in questions, thread IDs and clarification replies. |
| Retrieval | The agent rejects a suspicious batch before reranking or sending the passages to the answer model. Check the indexed source if a legitimate passage is flagged. |
| Arithmetic | Supply amounts in compatible units. The agent rejects common mixed currencies and scale labels and checks that calculator inputs occur in the supplied data. |
| Autonomous output | The agent checks citation and calculation references, then sends the cited passages and claims for one separate GPT review. An unsupported, uncertain or malformed verdict withholds the draft. |

The extra review applies to `agentic ask --autonomous` including human review. Direct retrieval, controlled tools, standalone calculations from user inputs and empty answers do not incur that review call. If a local check fails, earlier API calls may still incur charges.

Pattern checks can miss disguised instructions and may flag legitimate text. They do not inspect files before indexing or remove previously saved data. Do not enter secrets in the terminal or index confidential documents without permission. Verify high-impact figures against the report.

### Human review

Use an interactive PowerShell session. The diagram command works offline. The question below uses paid API calls. Add `--human-review` to `--autonomous` for clarification and optional budget extensions.

```powershell
& $lc -m financial_research_ai.agentic graph --autonomous --human-review
& $lc -m financial_research_ai.agentic ask "What were Toyota's consolidated sales revenues for the fiscal year I have in mind, in million yen?" --mode hybrid --autonomous --human-review --trace --max-retries 0
```

- **Clarification.** If prompted, enter a short answer such as `FY2026` (500 characters maximum). Press Enter without text to cancel. Your answer goes to GPT. Never provide credentials. Each clarification counts as a tool call. Only the dedicated budget prompt accepts approval. Never paste passwords, API keys or private account details into a reply.
- **Budget approval.** A separate prompt shows the proposed tool, arguments and limits that would increase. Type `APPROVE` to authorise this call. Any other input declines and stops the run. One extension is available per question. It raises each exhausted limit by one for that call. Repeated requests always stop.
- **Charges.** Limits count tools and searches, not dollars or GPT calls. An approved search can incur embedding, reranking and follow-up model charges. Declining does not reverse earlier charges.

See [example review paths](EXECUTION_PATHS.md#human-review). Keep the CLI running while paused. Interrupts are held in memory. Add `--thread-id ID` to save completed exchanges, including clarification replies, in SQLite. Cancelled and declined review runs do not add an exchange. Without `--human-review`, the original limits remain hard stops.

### Persistent conversations

From the repository root, install or update the [LangChain environment](#optional-langchain-pipeline) and use the same thread ID for related questions. Each command can run in a separate Python process.

```powershell
& $lc -m financial_research_ai.agentic ask "What were Toyota's consolidated sales revenues in FY2026 in million yen?" --autonomous --mode hybrid --thread-id toyota-sales --trace
& $lc -m financial_research_ai.agentic ask "And what about the previous year?" --autonomous --mode hybrid --thread-id toyota-sales --trace
& $lc -m financial_research_ai.agentic history --thread-id toyota-sales
```

The two questions use paid API calls. History displays completed exchanges offline. Choose a different ID for a new conversation or omit `--thread-id` to run without persistent memory. IDs are case-sensitive and accept 1 to 64 ASCII letters, digits, dots, underscores and hyphens, starting with a letter or digit. Run one question at a time per thread.

The first threaded question creates `.checkpoints/conversations.sqlite3` under the working directory. Keep using the same directory. The database can contain readable questions, answers, intermediate input checkpoints and sensitive figures. Keep the entire directory private, including SQLite sidecar files. Git ignores this directory, but cloud sync services may copy it. Thread IDs separate histories and do not restrict access.

Up to three recent completed exchanges are sent to OpenAI with each agent turn. Earlier turns remain available through `history`. The `--full-context` flag only affects search results in the current question. The trace and execution diagram show the inner research workflow.

### Compare autonomous context settings

The default sends each new search in full. Later turns keep full passages containing calculator inputs and short excerpts from the first two results of each earlier search. Use `--full-context` with `--autonomous` to send all previous results again, especially for comparisons across multiple reports.

```powershell
$margin = "Calculate Toyota's FY2026 consolidated operating margin using operating income and sales revenues from the annual results."
& $lc -m financial_research_ai.agentic ask $margin --mode hybrid --autonomous --trace
& $lc -m financial_research_ai.agentic ask $margin --mode hybrid --autonomous --trace --full-context
```

Both commands make paid requests and may retrieve different passages. The search payload estimate compares the outgoing search JSON with the full JSON for the same history. It excludes tool schemas, instructions, other messages and outputs. Use the API usage estimate for cost.

### Choose report search or ratio calculation with ToolNode

```powershell
& $lc -m financial_research_ai.agentic graph --use-tools
& $lc -m financial_research_ai.agentic ask "Operating income is 21 million and revenue is 120 million. What is the operating margin?" --use-tools --trace
& $lc -m financial_research_ai.agentic ask $question --use-tools --mode hybrid --max-retries 1 --trace
```

The diagram runs offline. Both ask commands use a paid GPT planning call. Supply two explicit decimal amounts in the same units for a ratio. The calculator runs locally without a report index and prints the division, multiple and percentage. Check the displayed operand order.

To calculate one operating margin from indexed reports, specify the company, fiscal year and scope.

```powershell
& $lc -m financial_research_ai.agentic ask "Calculate Toyota's FY2026 consolidated operating margin using operating income and sales revenues from the annual results." --mode hybrid --use-tools --trace --max-retries 1
```

Look for `search_reports`, then `calculate_margin` and `calculate_ratio` in the trace. The answer includes the formula and PDF pages. The calculator step does not count against the search retry limit.

For report questions GPT can request a search or decline. Each retry uses a new planning call in place of a separate query rewrite. The estimate includes planning. Use `--max-retries 0` for at most one search. Omit both workflow flags for direct retrieval.


### Calculate operating margin

Use positive revenue and the same units for both amounts. No API key or index is required.

```powershell
& $lc -m financial_research_ai.agentic margin --revenue 120 --operating-income 21 --trace
```

## Evaluation

Use the Toyota files and chunk settings above with [the supplied questions](eval/toyota.json). For a custom benchmark, supply matching labels with `--cases FILE`. Use a new `--output` path for each run or omit it to print results only.

### Evaluate one index or both

The SDK command evaluates SQLite chunks. The LangChain command compares SQLite and Chroma using PDF pages and requires both indexes. Override their locations with `--db FILE` and `--directory DIR`.

```powershell
& $sdk -m financial_research_ai evaluate --mode hybrid --retrieval-only
& $sdk -m financial_research_ai evaluate --top-k 5 --output reports/sdk.json
& $lc -m financial_research_ai.langchain_rag evaluate --mode bm25 --retrieval-only
& $lc -m financial_research_ai.langchain_rag evaluate --mode hybrid --top-k 5 --output reports/paired.json
```

`--retrieval-only` skips answer generation, grading and unanswerable questions. Use it with `--mode bm25` to run locally. Reranking still incurs GPT charges.

### Full comparison across six configurations

This runs 96 evaluations on the 16 supplied questions. See [benchmark results](eval/RESULTS.md) for metrics and estimated usage.

```powershell
foreach ($mode in "vector","hybrid","rerank") {
    & $lc -m financial_research_ai.langchain_rag evaluate --mode $mode --top-k 5 --output "reports/full_$mode.json"
    if ($LASTEXITCODE -ne 0) { break }
}
```

## Offline tests

Run either suite from the repository root. The SDK environment skips optional LangChain and LangGraph tests. The LangChain environment includes simulated tool calls, multi-search citation checks and execution limits. No API key or Toyota PDFs are required.

```powershell
& $sdk -m unittest discover -s tests -v
& $lc -m unittest discover -s tests -v
```

## Agent evaluation and regression testing

Run from the repository root in PowerShell using the LangChain environment. The default command runs 18 cases without a key, index, private reports or LangSmith export.

```powershell
$lc = ".\.venv-langchain\Scripts\python.exe"
& $lc -m financial_research_ai.agentic.evaluate
& $lc -m financial_research_ai.agentic.evaluate --output baseline.report.json
& $lc -m financial_research_ai.agentic.evaluate --baseline baseline.report.json --output current.report.json
& $lc -m unittest discover -s tests -p test_agent_evaluation.py
```

Use a fresh filename for each output. Root-level *.report.json files are Git-ignored. Reports contain case IDs, outcomes, tool names, checks, timings, model reply counts and estimated cost when available. Baselines must match the mode, dataset and checks. Exit code 1 means at least one expectation failed, even if it failed previously. A regression is a previously passing check that now fails. Time and cost are informational.

For an optional paid run, set OPENAI_API_KEY. The 11 eligible cases use the configured GPT planner and claim reviewer. The search tool returns fixed passages independent of query wording. No embeddings or private Chroma data are used. Responses to clarification are simulated. Scenarios that force particular faulty model replies or budget overruns run offline only.

```powershell
& $lc -m financial_research_ai.agentic.evaluate --live --output live-baseline.report.json
```

To compare a later live run, add `--baseline live-baseline.report.json` and change the output filename. Each case runs once. Review failures individually before treating a model change as persistent. [Scenario definitions](eval/agent_cases.json) and [scoring notes](LESSONS.md#phase-7i2-to-7i4---agent-evaluation).

The [recorded live run](eval/RESULTS.md#live-agent-results) passed 11/11 cases. To compare a new run with your own saved baseline, use a fresh output filename. This command incurs API charges.

```powershell
& $lc -m financial_research_ai.agentic.evaluate --live --baseline live-baseline.report.json --output live-comparison.report.json
```

## Local MCP server

Run from the repository root. Refresh the LangChain extra once for an existing environment.

```powershell
$lc = ".\.venv-langchain\Scripts\python.exe"
& $lc -m pip install -e ".[langchain]"
& $lc -m financial_research_ai.agentic.mcp_server --help
& $lc -m unittest discover -s tests -p test_mcp_server.py -v
```

The test starts its own server and uses a temporary index. To launch the server directly, use the following command.

```powershell
& $lc -m financial_research_ai.agentic.mcp_server --directory .chroma/toyota_words --top-k 5
```

A blank terminal is normal. The server waits for MCP messages over standard input. Stop it with Ctrl+C. A client normally launches this command itself. No HTTP port is required. Default BM25 needs no API key. Add `--mode hybrid` at server startup to use OpenAI query embeddings. Connect only trusted clients because search returns report text.

| Tool | Required fields | Structured result |
|---|---|---|
| `search_reports` | `query` as a string of 1 to 500 characters | `hits` with chunk ID, source, page, text and BM25 or RRF score |
| `calculate_ratio` | `numerator` and `denominator` as decimal strings | `formula` with the ratio and percentage |

Search requires an existing Chroma index. The server uses local BM25 and returns up to five hits by default. Set the limit from 1 to 20 at startup. The calculator works without an index. The agent calls tools directly by default. Use [autonomous MCP mode](#autonomous-agent-with-mcp) to route them through the server.

## Local MCP client

Run these commands from the repository root using the [server environment](#local-mcp-server). Each command starts and closes its own server process. No separate terminal is needed. BM25 works offline. Hybrid requires OPENAI_API_KEY and sends each search query to OpenAI for paid embedding.

```powershell
$lc = ".\.venv-langchain\Scripts\python.exe"
& $lc -m financial_research_ai.agentic.mcp_client list
& $lc -m financial_research_ai.agentic.mcp_client calculate_ratio 21 120
& $lc -m financial_research_ai.agentic.mcp_client --top-k 2 search_reports "Toyota FY2026 operating income"
& $lc -m financial_research_ai.agentic.mcp_client --mode hybrid --top-k 5 search_reports "Toyota FY2026 operating income"
& $lc -m financial_research_ai.agentic.mcp_client interactive
```

In interactive mode, enter `list` to inspect the schemas. Enter `calculate_ratio`, then supply `21` and `120` at the two prompts. Enter `search_reports` followed by your query. Enter `quit` to close the session.

Place `--mode`, `--directory` and `--top-k` before the command. These settings apply for the whole session. Search prints full passages and citation metadata to the terminal. Treat this output as private. A BM25 match alone does not verify a claim. The client runs local tools directly and does not generate a GPT answer.

## Autonomous agent with MCP

From the repository root, use the LangChain environment with OPENAI_API_KEY set. The agent starts and closes the server automatically. The examples use paid GPT requests and may send retrieved report text to OpenAI.

```powershell
$lc = ".\.venv-langchain\Scripts\python.exe"
$question = "Calculate Toyota's FY2026 operating margin."
& $lc -m financial_research_ai.agentic ask $question --autonomous --mcp --trace
& $lc -m financial_research_ai.agentic ask $question --autonomous --mode bm25 --trace
& $lc -m financial_research_ai.agentic ask $question --autonomous --mcp --mode hybrid --trace
```

The first command uses MCP. The second calls the local tools directly with the same retrieval method. The model may choose different queries each time. The third command combines BM25 and vector rankings with reciprocal rank fusion. It adds one paid query embedding per search and reuses the stored document vectors. With MCP, BM25 is the default and `--top-k` accepts 1 to 20. Use `--directory` to select the existing Chroma index. Add `--human-review` for local clarification and budget approval. Without MCP, search defaults to vector and all original modes remain available.

For a free integration test with scripted model decisions, use the following command.

```powershell
& $lc -m unittest discover -s tests -p test_mcp_agent.py -v
```

## Compare local and MCP workflows

Run from the repository root. The comparison uses a temporary synthetic Chroma index, scripted GPT responses and one local MCP server. No keys or Toyota files are needed.

```powershell
$lc = ".\.venv-langchain\Scripts\python.exe"
& $lc -m financial_research_ai.agentic.compare_mcp
& $lc -m financial_research_ai.agentic.compare_mcp --output comparison.report.json
& $lc -m unittest discover -s tests -p "test_mcp*.py" -v
```

The second command repeats the comparison and writes a new report. Choose an unused filename ending in `.report.json` in the repository root to keep it Git-ignored. An unmet scenario expectation or a behavioural difference produces a nonzero exit status. Timings are informational. See [comparison results](eval/RESULTS.md#local-and-mcp-comparison).

The client launches the configured Python environment in isolated mode. BM25 forwards no API key. For hybrid search, set `MCP_EMBEDDING_API_KEY` to use a separate embedding credential in the child process. Otherwise the client forwards `OPENAI_API_KEY` for hybrid only. The agent still needs its own OpenAI key. Never supply keys as command arguments.

Only run the bundled server from a trusted installation. The client checks tool names and input schemas, uses local descriptions and validates structured responses. The server performs the calculation once. Reduce `--top-k` if a search exceeds the 256 KiB structured payload limit. These checks do not sandbox the child process or authenticate third-party services.
