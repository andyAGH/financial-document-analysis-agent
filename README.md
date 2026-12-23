# Financial Document Analysis Agent

[GitHub repository](https://github.com/andyAGH/financial-document-analysis-agent) · [Command guide](GUIDE.md)

Ask a question about a financial report and get an answer with PDF page citations. Use `search` to inspect the passages behind an answer or `evaluate` to compare how well two Python pipelines find and use evidence.

> **How much less cash did Toyota use for investing activities in FY2026 than in FY2025?**
>
> Toyota used ¥2,669.4 billion less.
>
> *Toyota FY2026 financial summary, PDF page 8.*

See [GUIDE.md](GUIDE.md) for setup instructions, all 14 commands and worked examples.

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

## Evaluation summary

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

[Full results](eval/RESULTS.md) · [All 14 commands](GUIDE.md#command-reference) · [Run all six configurations](GUIDE.md#full-comparison-across-six-configurations)
