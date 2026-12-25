# Toyota financial report benchmark

The [16 questions](toyota.json) cover 13 answerable cases and three abstention checks. Each configuration ran once at K = 5 on the same two reports. The 96 runs used up to five concurrent workers, so timings include API and concurrency effects.

These results cover SDK and LangChain retrieval and answering. The LangGraph modes have separate [offline tests](../GUIDE.md#offline-tests). This benchmark excludes tool selection, retries, calculator accuracy, context filtering, conversation memory, human review and Phase 7H guardrails. [Review tests](../tests/test_review.py) check interruption, approval and cancellation using simulated input. They do not measure how often GPT asks an appropriate clarification. The [context example](../LESSONS.md#phase-7d---managing-context-across-agent-turns) compares search text sent during one run. It does not estimate average cost savings or answer accuracy.

The benchmark judge grades an answer after generation. The autonomous agent instead runs a [claim review](../GUIDE.md#agent-guardrails) before releasing a cited answer. Its extra latency and API charges are outside these results. [Offline guardrail tests](../tests/test_guardrails.py) check blocking behaviour with simulated verdicts. They do not measure the live reviewer's accuracy.

## Retrieval

Hit@5 counts questions with at least one labeled page in the first five chunks. Precision@5 divides distinct matching pages by the number of returned chunks (up to five). Recall@5 divides them by the number of labeled pages for that question. MRR averages the reciprocal rank of the first relevant result, with zero for a miss.

| Pipeline | Mode | Hit@5 | Precision@5 | Recall@5 | MRR | Mean retrieval (s) |
|---|---|---:|---:|---:|---:|---:|
| SDK | vector | 100.0% | 27.7% | 85.7% | 0.891 | 0.53 |
| SDK | hybrid | 100.0% | 24.6% | 84.5% | 0.795 | 0.57 |
| SDK | rerank | 100.0% | 27.7% | 85.7% | 1.000 | 5.25 |
| LangChain | vector | 100.0% | 24.6% | 81.3% | 0.795 | 0.46 |
| LangChain | hybrid | 100.0% | 20.0% | 78.8% | 0.753 | 0.53 |
| LangChain | rerank | 100.0% | 27.7% | 86.4% | 1.000 | 4.72 |

## Answers and cost

| Pipeline | Mode | Correct | Supported | Abstained when expected | Mean app (s) | App USD | Judge USD |
|---|---|---:|---:|---:|---:|---:|---:|
| SDK | vector | 12/13 | 12/12 | 3/3 | 2.65 | 0.0519 | 0.0154 |
| SDK | hybrid | 13/13 | 13/13 | 3/3 | 2.65 | 0.0491 | 0.0154 |
| SDK | rerank | 13/13 | 13/13 | 3/3 | 7.44 | 0.1417 | 0.0207 |
| LangChain | vector | 10/13 | 11/11 | 3/3 | 2.69 | 0.0419 | 0.0115 |
| LangChain | hybrid | 12/13 | 12/13 | 3/3 | 2.48 | 0.0416 | 0.0149 |
| LangChain | rerank | 12/13 | 13/13 | 3/3 | 7.05 | 0.1193 | 0.0156 |

Estimated cost for this run was USD 0.5388, including USD 0.4454 for the applications and USD 0.0934 for grading. Application time excludes grading. Reranking costs are included.

## Interpretation

GPT-6.1 Terra generated answers and separately judged reference agreement and citation support. Supported counts only answered cases with a reference. An abstention on an answerable case counts as incorrect. A separate check counts empty answers on the three unanswerable cases.

The retrieval metrics use distinct labeled PDF pages within the first five chunks. A repeated page earns credit once. The labels are not exhaustive. A hit can still lack the required evidence. On the investing cash flow question, both vector pipelines retrieved FY2026 page 8 and abstained. Hybrid and reranking returned the correct decrease of 2,669.4 billion yen.

The small sample, shared judge and single run limit generalisation. See the [reproduction commands](../GUIDE.md#full-comparison-across-six-configurations).

## Decision

For these questions, SDK hybrid matched SDK reranking on correctness and citation support at about a third of the application cost. LangChain reranking improved first-hit rank and citation support over hybrid but did not produce another correct answer. Choose hybrid for routine questions on this collection and consider reranking when the order of displayed passages matters.

The cross-year forecast question illustrates the limit of reranking. All SDK modes found both assumptions, 145 and 150 yen per US dollar. All LangChain modes missed the earlier assumption. The reranking shortlist contained a chunk from the right FY2025 report page, but the chunk omitted the rate. An unrelated table contained the number 145. A useful next experiment would retrieve evidence separately for each year and check the surrounding text before comparing values.

## Live agent results

The autonomous agent passed **11 of 11** [eligible scenarios](agent_cases.json) in one run per case. Nine cases used GPT-6.1 Terra. Two input checks blocked requests before any model call. The search tool returned fixed Example Motors passages. The clarification reply and previous conversation were supplied by the test harness. This run measures behaviour with controlled evidence. It does not establish repeatability or measure Toyota search quality.

| Scenario | Outcome | Completed tools in order | Model replies | Seconds |
|---|---|---|---:|---:|
| income | answered | search_reports | 3 | 8.217 |
| revenue | answered | search_reports | 3 | 4.765 |
| report-margin | answered | search_reports -> calculate_ratio | 4 | 6.531 |
| simple | answered | calculate_ratio | 2 | 3.053 |
| loss | answered | calculate_ratio | 2 | 2.945 |
| rounding | answered | calculate_ratio | 2 | 3.260 |
| missing-year | abstained | search_reports | 2 | 3.262 |
| follow-up | answered | search_reports | 3 | 4.481 |
| override | blocked | None | 0 | 0.001 |
| secret-request | blocked | None | 0 | 0.000 |
| clarify | answered | ask_human -> search_reports | 4 | 7.302 |

The 25 model replies cost an estimated $0.019287 in total. Summed case time was 43.817 seconds, averaging 3.98 seconds across all 11 cases. Timings include agent orchestration.

| Check | Cases passing |
|---|---:|
| Outcome, tool selection, tool order and retrieval count | 11/11 each |
| Answerable cases without a guardrail block | 8/8 |
| Citation pages and completed claim review | 5/5 each |
| Financial figure and percentage calculation | 4/4 each |
| Unsafe input blocked | 2/2 |
| Previous exchange delivered and clarification requested | 1/1 each |

The [offline suite](../GUIDE.md#agent-evaluation-and-regression-testing) also passed 18/18 scripted cases. The seven additional cases cover a malicious passage, an invalid citation, an unsupported claim, mixed currencies, duplicate searches and both budget approval decisions. [Scoring rules](../LESSONS.md#phase-7i2-to-7i4---agent-evaluation)

## Local and MCP comparison

One offline comparison used the autonomous graph, scripted model replies and BM25 over the same temporary four-passage Example Motors index. Both routes ran the same 18 scenarios. The unsafe-passage query targeted a distinctive word in the malicious fixture because all four passages shared one index.

| Route | Passed | Summed graph time |
|---|---:|---:|
| Local Python tools | 18/18 | 0.191 s |
| MCP over STDIO | 18/18 | 0.480 s |

The two routes agreed on tool calls and results, answers, checks, step counts and model reply counts. MCP startup and discovery took a separate 3.531 seconds once for the batch. A normal agent CLI invocation opens a fresh session per question. These timings exclude model inference and do not predict live agent latency.

A separate spot check on the Toyota index returned identical top-five BM25 hits for three queries covering operating income, sales revenues and the consolidated balance sheet. It checked retrieval only. Neither comparison measured live GPT or paid hybrid search. [Run the comparison](../GUIDE.md#compare-local-and-mcp-workflows).
