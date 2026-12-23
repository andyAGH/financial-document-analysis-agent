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

### Export the workflow

Print the [compiled workflow](WORKFLOW.md) or save it locally. No API key, PDF or database is required.

```powershell
& $lc -m financial_research_ai.agentic graph
& $lc -m financial_research_ai.agentic graph --output workflow-preview.md
& $lc -m financial_research_ai.agentic graph --output workflow-preview.mmd
```

Use a new filename in an existing folder. Open a Markdown export in a Mermaid-enabled preview or on GitHub. Use the .mmd format for raw Mermaid source.

### Record a question's execution path

```powershell
& $lc -m financial_research_ai.agentic ask $question --mode hybrid --trace --path-output reports/question-path.md
```

The normal ask charges apply. Saving the path adds no API calls. Use --path-output with or without --trace. The file contains node visits and branch labels only. The terminal trace includes query and source details. See [example paths](EXECUTION_PATHS.md).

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

```powershell
& $sdk -m unittest discover -s tests -v
& $lc -m unittest discover -s tests -v
```
