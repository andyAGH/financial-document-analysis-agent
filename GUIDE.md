# Financial Research AI guide

[Project overview](README.md) · [Commands](#command-reference) · [SDK setup](#getting-started) · [LangChain setup](#optional-langchain-pipeline) · [Evaluation](#full-comparison-across-six-configurations)

## Architecture

Each pipeline builds its own index once and reuses it for later questions. Both use `text-embedding-3-small` for document and question embeddings. BM25 can search the saved text without embedding the question.

```mermaid
flowchart TD
    PDF["Public report PDFs"]
    Q["Research question"]
    subgraph SDK["Python and OpenAI SDK"]
        A["pypdf and page-local word chunks"] --> B["Embed and save to SQLite"]
        B --> C["Exact cosine or BM25 or hybrid RRF"]
        C --> D["Ranked SDK passages"]
        C -->|Hybrid shortlist| E["Optional GPT reranking"] --> D
    end
    subgraph LC["LangChain"]
        F["PyPDFLoader and recursive splitting"] --> G["OpenAIEmbeddings and ChromaDB"]
        G --> H["HNSW cosine or BM25 or hybrid RRF"]
        H --> I["Ranked LangChain passages"]
        H -->|Hybrid shortlist| R["Optional GPT reranking via LCEL"] --> I
    end
    PDF --> A
    PDF --> F
    Q --> C
    Q --> H
    D -->|ask| J["Question and numbered evidence"]
    I -->|ask via LCEL| J
    J --> K["GPT-6.1 Terra structured answer"]
    K --> L["Validate IDs and attach PDF citations"]
    D -.-> M["Evaluation against labeled questions"]
    I -.-> M
    L -.-> M
```

`search` stops at ranked passages. `ask` uses the selected pipeline's prompt and validates the returned passage IDs against that request's results. `evaluate` can measure retrieval alone or include generation and grading.

## Command reference

Run examples in PowerShell from the repository root after installing the relevant environment. All 14 subcommands accept `--help`. The installed `financial-research-ai` entry point also runs the SDK CLI.

| Task | [SDK CLI](src/financial_research_ai/__main__.py) | [LangChain CLI](src/financial_research_ai/langchain_rag/__main__.py) |
| --- | --- | --- |
| Display usage | `--help`, `--version` | `--help` |
| Check the setup | `analyze [--model ID]` sends a synthetic table | `check` runs a simulated chain |
| Inspect reports | `read PDF [--page N] [--output FILE]` | `preview PDF...` |
| Split or compare passages | `chunk PDF... --output FILE [--size N] [--overlap N]` | `compare PDF... [--page N] [--budgets]` |
| Build an index | `embed JSON [--db FILE]` | `embed PDF... [--directory DIR]` |
| Retrieve passages | `search "QUESTION"` | `search "QUESTION" [--verify-exact]` |
| Generate a cited answer | `ask "QUESTION"` | `ask "QUESTION"` |
| Run the benchmark | `evaluate` scores SDK chunks | `evaluate` compares both pipelines on pages |

**Options shared by several commands**

- Both CLIs support `--top-k N` on `search`, `ask` and `evaluate`. The default is 5.
- SDK retrieval accepts `--db FILE` and `--mode vector` (default), `bm25`, `hybrid` or `rerank`. Use `--prompt-key` on SDK commands that use OpenAI to enter a key privately.
- LangChain retrieval supports `--mode vector` (default), `bm25`, `hybrid` and `rerank`. It accepts `--directory DIR`. The paired evaluator also accepts `--db FILE` for the SDK index.
- Both evaluators accept `--cases FILE`, `--retrieval-only` and `--output FILE`. Omit the output option to print results without saving. Choose a new filename for each export.

**Run a first comparison**

Create the local `reports` folder and place the two text-based PDFs there using the filenames below. The PDFs and indexes are excluded from Git. Other reports need matching benchmark labels. Set `OPENAI_API_KEY` in your environment before embedding. These commands send report text and questions to OpenAI and incur API charges.

```powershell
$sdk = ".\.venv\Scripts\python.exe"
$lc = ".\.venv-langchain\Scripts\python.exe"
$pdfs = @("reports/toyota_2025_4q_summary_en.pdf", "reports/toyota_2026_4q_summary_en.pdf")
$question = "Why did Toyota's operating profit decrease in FY2026?"

# Build each index once. Skip this block if both indexes already exist.
& $sdk -m financial_research_ai chunk @pdfs --output reports/toyota_chunks.json
& $sdk -m financial_research_ai embed reports/toyota_chunks.json
& $lc -m financial_research_ai.langchain_rag embed @pdfs

# Compare cited answers, then evaluate retrieval across the labeled questions.
& $sdk -m financial_research_ai ask $question
& $lc -m financial_research_ai.langchain_rag ask $question
& $lc -m financial_research_ai.langchain_rag evaluate --retrieval-only
```

For a local check without a key or PDFs, run the [SDK tests](#getting-started) or the [LangChain smoke test](#optional-langchain-pipeline).

## Getting started

Setup and offline tests require no API key.

From the repository root in Windows PowerShell, create a Python 3.14 environment and install the package in editable mode.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

Run the application and tests.

```powershell
.\.venv\Scripts\python.exe -m financial_research_ai --help
.\.venv\Scripts\python.exe -m financial_research_ai --version
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

In VS Code, run **Python: Select Interpreter** from the Command Palette and choose `.venv\Scripts\python.exe`.

## Analyze a synthetic income statement

Run this command in an interactive PowerShell terminal. Enter an [OpenAI API key](https://platform.openai.com/api-keys) at the hidden prompt. The command uses the key for this run only. API usage may incur charges.

```powershell
.\.venv\Scripts\python.exe -m financial_research_ai analyze --prompt-key
```

If your environment already provides `OPENAI_API_KEY`, omit `--prompt-key`. Override the default model (GPT-6.1 Terra, `gpt-6.1-terra`) with `--model MODEL_ID`.

The command sends the built-in synthetic table and instructions to the [Responses API](https://developers.openai.com/api/docs/quickstart). It prints token usage and an estimated USD cost per response. The estimate uses standard [GPT-6.1 Terra pricing](https://developers.openai.com/api/docs/models/gpt-6.1-terra) or [GPT-6.2 Sol pricing](https://developers.openai.com/api/docs/models/gpt-6.2-sol), including reported cache reads, 30-minute writes and long-context rates. Rates are maintained in `pricing.py`. Missing usage or unknown prices produce an unavailable estimate. Verify the answer by dividing operating income by revenue. The margins are 15% (15/100) and 17.5% (21/120), an increase of 2.5 percentage points. The table does not establish why the margin changed.

Tests use simulated responses and require no credentials.

## Project layout

- `src/financial_research_ai/` contains the application package and command-line entry point.
- `tests/` contains standard library unit tests.
- `pyproject.toml` defines the package, build configuration, and command-line script.

## Data and credentials

Use public or synthetic financial data only. Keep API credentials in environment variables and exclude local configuration files from version control.

## Read an annual report locally

Use a public, text-based PDF. Replace the example path with your own. The reader works without an API key and makes no network requests.

```powershell
.\.venv\Scripts\python.exe -m financial_research_ai read "C:\Reports\Annual Report.pdf"
.\.venv\Scripts\python.exe -m financial_research_ai read "C:\Reports\Annual Report.pdf" --page 12
.\.venv\Scripts\python.exe -m financial_research_ai read "C:\Reports\Annual Report.pdf" --output results.report.json
```

The default reads all pages and previews up to 800 characters from the first page containing text. Use --page to read one page in full. Page numbers follow PDF viewer order starting at 1 and can differ from printed labels. JSON exports contain the source filename and the selected pages with their numbers and text. Choose a new output filename each time. Git ignores PDFs, the reports folder and root-level *.report.json files.

Check financial tables against the original PDF. Text extraction approximates layout and does not reconstruct structured tables or run OCR. Pages without text are flagged. The analyze command still uses the synthetic example.

## Chunk reports for retrieval

Run from the project root with one or more PDFs. Choose a fresh output filename for each run.

```powershell
.\.venv\Scripts\python.exe -m financial_research_ai chunk reports/toyota_2025_4q_summary_en.pdf reports/toyota_2026_4q_summary_en.pdf --size 200 --overlap 30 --output reports/toyota_chunks.json
```

The local reader counts whitespace-separated words. It favors a line break in the last fifth of each window and repeats 30 words within a page by default. Overlap must be nonnegative and smaller than the size. Smaller windows narrow search results. Larger windows retain more context. Overlap adds repeated text to the future embedding workload. These settings do not guarantee complete tables or repeated column headings.

The JSON contains the settings and a chunks array. Each entry identifies its source filename, one-based PDF page and one-based index within that page. Character offsets refer to the extracted page string, starting at zero with an exclusive end. Rebuild the index after changing the documents or settings because chunk IDs use position. Files under reports/ stay out of Git. No embedding or API call is made.

## Embed a chunk collection

Run this from the repository root with OPENAI_API_KEY set and permission to create embeddings.

```powershell
.\.venv\Scripts\python.exe -m financial_research_ai embed reports/toyota_chunks.json
```

The command sends chunk text to OpenAI in batches of up to 32. Standard embedding charges apply. It saves the original chunk metadata and text plus 1,536 little-endian float32 values per vector in reports/toyota_chunks.sqlite3. SQLite is included with Python. No separate database service is required.

Repeat the command to resume after an interruption. Committed batches are reused. Use a separate database for each collection or changed chunk settings, for example --db reports/experiment.sqlite3. Keep databases out of version control and avoid simultaneous edits on synced devices. This step stores vectors for subsequent retrieval.

## Search embedded passages

From the project root, with the embedding database built and OPENAI_API_KEY set, run

```powershell
.\.venv\Scripts\python.exe -m financial_research_ai search "Why did Toyota's operating profit decrease in 2026?" --top-k 3
```

The default database is reports/toyota_chunks.sqlite3. Use --db for another collection. Only the question is sent to OpenAI for embedding. The CLI opens SQLite read-only and compares that vector with every stored vector using cosine similarity (dot product divided by both vector lengths). It returns up to five passages by default, highest score first, with ties ordered by chunk ID.

Scores measure similarity, not confidence. Matching passages can overlap or refer to different years. Check the source, PDF page and reporting period before drawing conclusions. Search returns original passages without generating an answer.

## Ask a question with PDF citations

After embedding the reports, run the following from the project root.

```powershell
.\.venv\Scripts\python.exe -m financial_research_ai ask "Why did Toyota's operating profit decrease in 2026?" --top-k 5
```

Use --db for another collection or --prompt-key to enter a key interactively. The default database is reports/toyota_chunks.sqlite3. The key needs access to embeddings and Responses. Both calls incur API charges. Use only reports you are permitted to send to OpenAI.

The command embeds the question, ranks the stored vectors locally and sends the question and selected passages to GPT-6.1 Terra. It requests structured statements with passage IDs. Python checks the IDs and attaches the corresponding source filenames and one-based PDF page numbers. Missing or invalid references cause the answer to be withheld. The model can flag partial or insufficient evidence.

A valid reference does not prove the claim. Review the PDF and use search with the same question and options to inspect the retrieval results. Increasing --top-k can supply additional evidence and increases prompt size.

## Evaluate retrieval and cited answers

The 16-case benchmark in [eval/toyota.json](eval/toyota.json) targets the original 200-word Toyota collection. Check and relabel the relevant chunk IDs if changing the documents or chunk boundaries. Use --cases and --db for another labeled collection.

```powershell
.\.venv\Scripts\python.exe -m financial_research_ai evaluate --retrieval-only --top-k 3
.\.venv\Scripts\python.exe -m financial_research_ai evaluate --top-k 5 --output reports/eval_run.json
```

Choose a new filename for each run. Both modes incur API charges. Retrieval-only embeds the answerable questions and skips GPT. Full mode runs the same retrieval and generation functions as ask. It sends the reference, generated claims and their cited passages to a separate GPT-6.1 Terra call for grading when an answerable case produces claims. Reference answers are withheld during generation.

- Hit rate measures whether at least one labeled chunk was returned. Precision divides relevant hits by returned passages. Recall divides by all labeled relevant chunks. Reciprocal rank is one divided by the first relevant rank, or zero for a miss.
- Correctness scores an answer against its reference. Faithfulness requires all claims to be supported by their cited passages. Both are binary model judgments. Abstaining on answerable questions counts as incorrect and is excluded from faithfulness.
- For questions with no relevant passage, use an empty relevant array and null reference. Only abstention is scored for these cases.
- Means are per eligible question. The report includes sample counts, ranked IDs, rendered answers, grading notes, average latency and separate total estimated application and grading charges. Application latency excludes grading.

These are diagnostic checks. Labels may omit useful passages, and the same model generates and grades answers. Review the saved claims and PDF pages manually before generalizing from this small sample.

## Compare retrieval modes

Use --mode vector (default), bm25 or hybrid with search, ask and evaluate.

```powershell
.\.venv\Scripts\python.exe -m financial_research_ai search "FY2026 operating income" --mode bm25
.\.venv\Scripts\python.exe -m financial_research_ai search "FY2026 operating income" --mode hybrid
.\.venv\Scripts\python.exe -m financial_research_ai ask "How did overseas vehicle sales change in FY2026?" --mode hybrid
.\.venv\Scripts\python.exe -m financial_research_ai evaluate --mode hybrid --retrieval-only --top-k 5
```

BM25 computes keyword statistics from the stored passage text on each query. It favors rare terms, discounts repeated occurrences and accounts for passage length (k1 = 1.2, b = 0.75). It normalizes case and thousands separators. BM25 search and retrieval-only evaluation work offline on the existing SQLite database. Answers and model grading still use OpenAI.

Hybrid search embeds the question once. Each ranker contributes up to max(10, 2 x K) candidates. Reciprocal Rank Fusion sums 1 / (60 + rank) for each list containing the chunk, starting at rank 1. Ties use chunk ID. A query without keyword hits retains the vector ordering. The CLI displays the score for the selected method. Scores across methods use different scales.

In a three-question Toyota retrieval check at K=5, vector precision was 60%, hybrid 40% and BM25 13.33%. The labels cover specific passages and overlapping evidence. Treat this as a small regression check and evaluate on a broader collection before changing defaults.

## Rerank hybrid results

```powershell
.\.venv\Scripts\python.exe -m financial_research_ai search "What were Toyota's consolidated sales revenues for FY2025 in billion yen?" --mode rerank
.\.venv\Scripts\python.exe -m financial_research_ai ask "Why did Toyota's operating profit decrease in 2026?" --mode rerank
.\.venv\Scripts\python.exe -m financial_research_ai evaluate --retrieval-only --mode rerank --output reports/rerank_trial.json
```

The rerank mode sends the question and up to max(10, 2 x K) hybrid candidates to GPT-6.1 Terra in one additional request. Use K from 1 to 20. Only use reports permitted for API processing. Even retrieval-only evaluation pays for this ranking call. The model orders the candidate IDs together. Python verifies each ID appears exactly once, preserves source metadata and selects the first K. The displayed RRF score is the initial hybrid score. The result number shows final rank. Reranking cannot recover evidence missing from the shortlist.

To compare modes, repeat the evaluation with vector and hybrid and distinct output filenames. The rerank report includes candidates in initial order and retrieved IDs in final order. Reranking time and cost are included in retrieval time and application cost.

One run on the three labeled Toyota retrieval questions at K=5 produced the following results. Latency includes API time. Estimated USD costs cover all three questions in each mode.

| Mode | Precision | Recall | Hit rate | MRR | Mean seconds | USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector | 60% | 54.72% | 100% | 1.000 | 0.887 | 0.000001 |
| Hybrid | 40% | 46.11% | 100% | 0.611 | 0.866 | 0.000001 |
| Reranked hybrid | 60% | 54.72% | 100% | 1.000 | 5.529 | 0.0182575 |

Vector remains the default. The benchmark is small, model ordering can vary and this comparison did not grade generated answers.

## Optional LangChain pipeline

The original CLI and SQLite index remain independent. To install the optional pipeline from a fresh checkout with Python 3.14 in PowerShell, run

```powershell
py -3.14 -m venv .venv-langchain
.\.venv-langchain\Scripts\python.exe -m pip install -e ".[langchain]"
```

Run the offline checks from the project root.

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag --help
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag check
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag preview reports/toyota_2025_4q_summary_en.pdf reports/toyota_2026_4q_summary_en.pdf
.\.venv-langchain\Scripts\python.exe -m unittest discover -s tests
```

The check passes synthetic documents through a recursive splitter, deterministic test embeddings, a temporary Chroma collection, a retriever, a prompt and a simulated model. It checks the pipeline wiring without measuring answer quality. The preview requires local PDF copies and counts chunks using the default 200-word limit and a 30-word overlap target. PDF pages remain separate.

The loader adapter isolates PyPDFLoader from the retiring langchain-community package. The model factory configures OpenAIEmbeddings and ChatOpenAI. Neither offline command makes paid model calls. Persistent indexing is available through the separate embed command below. The LangChain ask command composes retrieval and generation with LCEL. The SDK ask command runs independently.

Verified with x64 Python 3.14.6 on Windows 11 ARM64 under emulation. Native ARM64 wheels were not tested.

### Compare chunk boundaries offline

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag compare reports/toyota_2025_4q_summary_en.pdf reports/toyota_2026_4q_summary_en.pdf --page 6
```

Both splitters receive identical page text from PyPDFLoader in layout mode. Omit --page for totals only. The optional page number selects the detailed preview. Totals always cover each full report. Offsets start at zero and exclude the end position. The check rejects missing non-whitespace text. No vectors or files are written.

The original splitter uses up to 200 words and repeats 30 words within each page. The default LangChain recursive splitter uses up to 200 whitespace-separated words and tries paragraph breaks, line breaks, spaces and individual characters in order. It packs smaller pieces together when they fit. Its 30-word overlap is a target. Some boundaries share no text. Spaces used to align tables do not consume the word budget. Inspect previews before embedding.

### Word and token budgets

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag compare reports/toyota_2025_4q_summary_en.pdf reports/toyota_2026_4q_summary_en.pdf --budgets --page 6
```

The --budgets option compares four strategies on the same layout text. Omit --page to print totals without previews. The original sliding window uses 200 words and 30 words of overlap. The three LangChain recursive runs use character (1000/150), whitespace word (200/30) and token (400/60) size/overlap targets. The word and token runs change the length function while keeping the separator order. Chunk offsets remain character positions within each page.

Token counts use tiktoken with the text-embedding-3-small encoding. On first use the tokenizer may download its vocabulary. Document text stays local. Counts include repeated text. Short means fewer than 30 words, a diagnostic threshold rather than a quality score. Overlap counts adjacent chunks sharing non-whitespace content within the same page. A target overlap is not guaranteed.

| Strategy | FY2025 | FY2026 | Total tokens | Peak tokens | Short chunks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 65 | 69 | 53,975 | 1,021 | 3 |
| Recursive characters | 202 | 246 | 49,129 | 319 | 175 |
| Recursive words | 70 | 74 | 50,316 | 1,015 | 11 |
| Recursive tokens | 96 | 107 | 50,862 | 397 | 34 |

The comparison does not build an index or change the default splitter. Evaluate retrieval on relabeled passages before choosing a permanent configuration.

### Persist LangChain word embeddings in Chroma

With OPENAI_API_KEY set, run from the project root.

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag embed reports/toyota_2025_4q_summary_en.pdf reports/toyota_2026_4q_summary_en.pdf
```

This sends chunk text to OpenAI using text-embedding-3-small. Only use documents you may send to the API. Token counts and USD charges shown are estimates. Chroma calls OpenAIEmbeddings.embed_documents through add_documents and saves each batch of up to 32 records. Each record includes the text, vector, filename, one-based PDF page and character offset.

The collection toyota_words_v1 lives in .chroma/toyota_words, separate from the original SQLite pipeline. The directory is ignored by Git but may sync with OneDrive. Avoid concurrent writers on synced devices. Repeat the same command to resume. Matching saved entries are skipped. If the input has changed, use a fresh directory such as --directory .chroma/experiment2.

### Semantic search with LangChain and Chroma

After indexing, run this from the project root with OPENAI_API_KEY set.

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag search "Why did Toyota's operating profit decrease in 2026?" --top-k 5 --verify-exact
```

LangChain embeds the question once with text-embedding-3-small. Chroma searches the saved vectors locally. Each result shows cosine similarity (1 minus cosine distance), filename, PDF page, chunk ID and passage. Higher scores mean closer vectors. Search does not generate an answer. Use --directory if you indexed in a custom location.

Chroma's Hierarchical Navigable Small World (HNSW) index connects nearby vectors. Sparse upper layers guide the search toward a likely region. The bottom layer explores nearby candidates. The ef_search setting controls the candidate list size, while --top-k controls the number returned (default 5). Approximate search can miss neighbors.

Omit --verify-exact for normal searches. This optional check loads all saved vectors and reuses the question vector to compare the returned IDs and order with exhaustive cosine ranking. Agreement measures retrieval of nearest neighbors, not factual relevance.

### LangChain keyword and hybrid search

Run these commands with an existing Chroma collection. No reindexing is required.

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag search "overseas vehicle sales" --mode bm25
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag search "overseas vehicle sales" --mode hybrid
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag ask "How did overseas vehicle sales change in FY2026?" --mode hybrid
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag evaluate --mode bm25 --retrieval-only
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag evaluate --mode hybrid --retrieval-only
```

BM25 loads the saved text from Chroma and scores keyword matches locally with the same Python scorer as the SDK. It reads all passages per query and can return fewer than K matches. BM25 search and retrieval-only evaluation need no API key. Generating answers still uses OpenAI.

Hybrid search embeds the question once and combines up to max(10, 2 x K) candidates from each ranking. Reciprocal rank fusion gives a chunk 1 / (60 + rank) for each list it appears in. The highest combined scores win. Compare scores within a mode only. Use --verify-exact with vector search only.

### LangChain reranking

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag search "FY2026 operating income" --mode rerank --top-k 5
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag ask "What was Toyota's FY2026 operating income?" --mode rerank
foreach ($mode in "vector","hybrid","rerank") {
    .\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag evaluate --mode $mode --retrieval-only --output "reports/comparison_$mode.json"
}
```

The LCEL retrieval chain keeps the first max(10, 2 x K) hybrid candidates, bounded by available chunks. GPT-6.1 Terra reads these passages together and returns a permutation of their IDs. Python checks every ID occurs exactly once before selecting K passages. The printed RRF scores describe the original ranking. Answer citations use the reordered passages.

Choose K from 1 to 20. Even search and retrieval-only evaluation send candidate text to OpenAI for a paid ranking call when there are at least two candidates. The paired evaluator runs both pipelines. Its reranking seconds and estimated USD are already included in application totals. Choose unused output filenames.

### Ask a report question

Run from the project root with OPENAI_API_KEY set and an indexed collection.

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag ask "Why did Toyota's operating profit decrease in 2026?" --top-k 5
```

Use --directory to select a different compatible Chroma directory. Vector and hybrid search send only the question for embedding. BM25 skips embedding. Ask also sends the question and retrieved passages to GPT-6.1 Terra. The command displays estimated embedding and generation costs using the project rates.

LangChain Expression Language (LCEL) connects steps with the pipe operator. In langchain_rag/ask.py, retrieve produces the question and matching passages. RunnablePassthrough.assign keeps both while the generation branch numbers passages, formats the prompt and invokes ChatOpenAI. The model returns statement text and passage IDs. Python validates each ID and looks up the original filename and one-based PDF page. Verify important claims against those pages because valid IDs alone cannot establish factual support.

### Compare the two RAG pipelines

Run from the project root with both indexes available and OPENAI_API_KEY set.

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag evaluate --top-k 5 --output reports/comparison.json
```

Choose a fresh output filename each time or omit --output to print only. The local JSON includes questions, reference answers, rankings, generated answers and grading reasons. Use --retrieval-only for a cheaper run that skips generation, grading and unanswerable cases. A full run also sends retrieved passages, generated answers and references to OpenAI. Override inputs with --cases, --db and --directory.

The selected mode applies to both pipelines. The SDK uses exact cosine for its vector ranking. LangChain uses the existing Chroma index. The benchmark alternates which pipeline goes first and checks that both indexes cover the same filenames and PDF pages. Both use text-embedding-3-small for vector queries and the same generation instructions. GPT-6.1 Terra generates answers and separately grades them. The comparison includes differences in parsing, chunking, retrieval and prompt formatting.

Labels in eval/toyota.json refer to original SQLite chunks. The evaluator maps them to distinct (filename, PDF page) pairs, retaining the top K chunk positions in each ranking. Only the first occurrence of each relevant page earns credit.

- Hit rate measures how often at least one labeled page appears.
- Precision measures distinct labeled pages found divided by returned chunk count.
- Recall measures the fraction of distinct labeled pages found. With 13 relevant pages, the best possible recall at five chunks is 5/13.
- MRR averages the reciprocal rank of the first labeled page, with zero for a miss.
- Correctness measures agreement with the reference. Abstaining on an answerable case counts as incorrect.
- Faithfulness measures whether all claims in an answered case are supported by their cited passages. The judge can make mistakes.
- Abstention measures how often the system withholds an answer for an unanswerable question.

Summary times are per-case means including API latency. The SDK opens SQLite per question and Chroma reuses an open collection. Application time excludes judging and initial setup. Estimated USD amounts are totals for each pipeline with grading reported separately. Compare page metrics within this run. Earlier chunk metrics use a different unit. A labeled page may contain unrelated chunks, so inspect the evidence as well.


### Full comparison across six configurations

The benchmark contains 13 answerable questions and 3 abstention checks. It covers financial results, segment drivers, cash flows, forecast assumptions and a comparison across fiscal years. The unanswerable cases ask about another company, a future actual result and a daily stock price.

```powershell
foreach ($mode in "vector","hybrid","rerank") {
    .\.venv-langchain\Scripts\python.exe -m financial_research_ai.langchain_rag evaluate --mode $mode --top-k 5 --output "reports/full_$mode.json"
    if ($LASTEXITCODE -ne 0) { break }
}
```

These commands run 96 pipeline evaluations across the two indexes. They incur embedding, generation, grading and reranking charges. Use fresh output paths. Review the results in [the benchmark report](eval/RESULTS.md) before interpreting differences across modes.

Most new questions have one labeled page. At five returned chunks, the maximum page precision for such a case is 20%. Use recall and first-hit rank alongside correctness. The labels identify known evidence and may omit other valid passages.
