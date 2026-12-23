# Financial Research AI

A Python project for answering financial research questions with evidence from public financial reports.

## Example research question

How did a company's operating margin change between two fiscal years, and what reasons did management give for the change?

The goal is to show the figures behind the calculation, cite the relevant passages, and distinguish management's explanation from the assistant's interpretation. When the sources lack evidence, the assistant should say what is missing.

## Roadmap

1. Load a sample report and preserve source details for each passage.
2. Use a language model API to answer questions about a supplied passage.
3. Add embeddings and vector search to retrieve evidence across reports.
4. Evaluate retrieval quality, numerical accuracy, and citation support against a small set of reference questions.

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

The four-case starter benchmark in eval/toyota.json targets the original 200-word Toyota collection. Check and relabel the relevant chunk IDs if changing the documents or chunk boundaries. Use --cases and --db for another labeled collection.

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
