# Financial Research AI

Ask a question about a financial report and get an answer with PDF page citations. Use `search` to inspect the passages behind an answer or `evaluate` to compare how well two Python pipelines find and use evidence.

> **How much less cash did Toyota use for investing activities in FY2026 than in FY2025?**
>
> Toyota used ¥2,669.4 billion less.
>
> *Toyota FY2026 financial summary, PDF page 8.*

## How it works

```mermaid
flowchart LR
    P[PDF reports] --> A[OpenAI SDK + SQLite]
    P --> B[LangChain + ChromaDB]
    A --> S[Search passages]
    B --> S
    Q[Question] --> S
    S --> R[Optional reranking]
    S --> G[Generate answer]
    R --> G
    G --> C[Check citations]
```

Both pipelines support keyword search (BM25), semantic search and hybrid search. Hybrid search combines keyword and semantic rankings. An optional GPT step reads the shortlist and reorders it before answering.

Python checks that citation IDs refer to retrieved passages. Review the cited pages to verify the claims.

## Try it locally

From the repository root in PowerShell, use Python 3.14 to install the SDK pipeline and run the tests. No API key or PDF is needed for this step.

```powershell
py -3.14 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -e .
& $python -m unittest discover -s tests
```

Save a public, text-based PDF as `reports/annual.pdf`. Preview it and split it into searchable passages locally.

```powershell
& $python -m financial_research_ai read reports/annual.pdf
& $python -m financial_research_ai chunk reports/annual.pdf --output reports/annual.json
```

Set `OPENAI_API_KEY` in your environment. The next commands send report text and your question to OpenAI and incur API charges. Build the index once, then reuse it for new questions.

```powershell
& $python -m financial_research_ai embed reports/annual.json
& $python -m financial_research_ai ask "How did operating income change?" --db reports/annual.sqlite3 --mode hybrid
```

## What the benchmark found

On two Toyota reports, **SDK hybrid search and SDK reranking both answered 13 of 13 questions correctly** and declined all three unanswerable questions. Hybrid averaged 2.65 seconds per response versus 7.44 seconds with reranking. A model graded the answers in this small, single-run comparison.

[All six benchmark results](eval/RESULTS.md) · [All 14 commands](GUIDE.md#command-reference) · [LangChain setup](GUIDE.md#optional-langchain-pipeline) · [Reproduce the benchmark](GUIDE.md#full-comparison-across-six-configurations)
