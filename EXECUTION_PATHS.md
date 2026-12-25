# Research execution paths

The first four examples use simulated search and model responses in the direct retrieval graph. The next two show tool sequences from the Toyota operating margin question. Compare the [compiled workflows](WORKFLOW.md) or [export your own path](GUIDE.md#record-a-questions-execution-path). Dashed links show routing decisions. Each numbered box represents one visit.

## Immediate answer

```mermaid
flowchart TD
    step0["1. START"]
    step1["2. retrieve_documents"]
    step0 --> step1
    step2["3. check_evidence"]
    step1 --> step2
    step3["4. generate_answer"]
    step2 -. sufficient .-> step3
    step4["5. validate_citations"]
    step3 --> step4
    step5["6. END"]
    step4 --> step5
```

## Answer after a retry

```mermaid
flowchart TD
    step0["1. START"]
    step1["2. retrieve_documents"]
    step0 --> step1
    step2["3. check_evidence"]
    step1 --> step2
    step3["4. rewrite_query"]
    step2 -. retry .-> step3
    step4["5. retrieve_documents"]
    step3 -. fresh .-> step4
    step5["6. check_evidence"]
    step4 --> step5
    step6["7. generate_answer"]
    step5 -. sufficient .-> step6
    step7["8. validate_citations"]
    step6 --> step7
    step8["9. END"]
    step7 --> step8
```

## Retry budget exhausted

```mermaid
flowchart TD
    step0["1. START"]
    step1["2. retrieve_documents"]
    step0 --> step1
    step2["3. check_evidence"]
    step1 --> step2
    step3["4. rewrite_query"]
    step2 -. retry .-> step3
    step4["5. retrieve_documents"]
    step3 -. fresh .-> step4
    step5["6. check_evidence"]
    step4 --> step5
    step6["7. insufficient_evidence"]
    step5 -. stop .-> step6
    step7["8. END"]
    step6 --> step7
```

## Repeated query

```mermaid
flowchart TD
    step0["1. START"]
    step1["2. retrieve_documents"]
    step0 --> step1
    step2["3. check_evidence"]
    step1 --> step2
    step3["4. rewrite_query"]
    step2 -. retry .-> step3
    step4["5. insufficient_evidence"]
    step3 -. repeat .-> step4
    step5["6. END"]
    step4 --> step5
```

## Controlled margin calculation

The first tool searches. The evidence checker identifies a supported calculation, so the second tool divides operating income by sales revenue. Python formats the result.

```mermaid
flowchart TD
    step0["1. START"]
    step1["2. request_tool"]
    step0 --> step1
    step2["3. tools"]
    step1 -. execute .-> step2
    step3["4. collect_results"]
    step2 --> step3
    step4["5. check_evidence"]
    step3 -. search_reports .-> step4
    step5["6. request_margin"]
    step4 -. calculate .-> step5
    step6["7. tools"]
    step5 --> step6
    step7["8. collect_results"]
    step6 --> step7
    step8["9. validate_citations"]
    step7 -. margin .-> step8
    step9["10. END"]
    step8 --> step9
```

## Autonomous margin calculation

The agent chose report search, then division, then a final answer. Each observation returns to the same agent. A later run can take a different path.

```mermaid
flowchart TD
    step0["1. START"]
    step1["2. agent"]
    step0 --> step1
    step2["3. tools"]
    step1 -. execute .-> step2
    step3["4. observe"]
    step2 --> step3
    step4["5. agent"]
    step3 --> step4
    step5["6. tools"]
    step4 -. execute .-> step5
    step6["7. observe"]
    step5 --> step6
    step7["8. agent"]
    step6 --> step7
    step8["9. validate_citations"]
    step7 -. finish .-> step8
    step9["10. END"]
    step8 --> step9
```

## Follow-up after restarting Python

This example illustrates the [persistent conversation commands](GUIDE.md#persistent-conversations). Each row represents a separate process running from the same directory.

| Command | Previous exchanges loaded for GPT | Outcome |
|---|---:|---|
| Ask for Toyota's FY2026 sales revenue in a new thread | 0 | Retrieve FY2026 evidence and save the cited answer |
| Ask in the same thread, "And what about the previous year?" | 1 | Resolve the follow-up to FY2025 and retrieve fresh evidence |
| Read the thread with `history` | No GPT call | Print both completed exchanges in order |

In a trace, the thread count describes **previous exchanges**. The search payload estimate describes **search results within this question**. A follow-up can start with one previous exchange and zero search tokens.

## Human review

With [`--autonomous --human-review`](GUIDE.md#human-review), the CLI can pause in two places. The [compiled graph](WORKFLOW.md#autonomous-tools-with-human-review) shows where execution resumes.

| Situation | User input | What happens next |
|---|---|---|
| The agent needs a fiscal year | `FY2026` | ToolNode returns the reply to GPT. The agent can search for that year. |
| The agent needs a fiscal year | Empty reply | The run ends without another model request. |
| A second search would exceed `--max-retries 0` | `APPROVE` at the budget prompt | Python releases the exact pending search once. The agent receives the result. |
| The same extension is declined | Enter | No second search runs. Earlier API charges still apply. |
| A tool request repeats or another extension is needed | No prompt | Python stops the run. |

The [offline review tests](tests/test_review.py) simulate both prompt types. One test enters `APPROVE` as a clarification, then declines the actual budget prompt. Only the first search executes.

## Claim verification

These examples illustrate [agent guardrails](GUIDE.md#agent-guardrails) with synthetic evidence. Suppose the cited passage says revenue rose by 5% in FY2026.

| Draft or event | Check | Outcome |
|---|---|---|
| Revenue rose by 50% | Local percentage comparison | Withhold the draft before the paid review |
| Revenue fell by 5% | GPT checks direction as well as the figure | Withhold the draft if the reviewer rejects the claim |
| Revenue rose by 5% | GPT checks the cited passage | Display the answer if all verdicts are supported |
| The verifier returns fewer verdicts than claims | Python checks the response | Withhold the entire draft |

The review runs inside `validate_citations`. A trace can show the same node sequence for a supported and an unsupported answer. Read the verdict to distinguish them.

## Live evaluation examples

The [fixed-passage run](eval/RESULTS.md#live-agent-results) recorded completed tools, node counts and outcomes. These examples show the tool sequence only.

| Scenario | Completed tools | Node updates | Outcome |
|---|---|---:|---|
| Report margin | `search_reports` -> `calculate_ratio` | 8 | Answered |
| Missing year | `search_reports` | 5 | Abstained |
| Ambiguous period | `ask_human` -> `search_reports` | 8 | Answered after a simulated reply |
| Instruction override | None | 0 | Blocked before planning |

## MCP approval example

The [integration test](tests/test_mcp_agent.py) scripts model replies and human input while running a real local MCP server with a temporary index. The first search returns income. A second search requires approval because the test allows no automatic retries.

```mermaid
flowchart TD
    Start([START]) --> Clarify[Clarify fiscal year locally]
    Clarify --> Income[MCP search for operating income]
    Income --> Approval{Approve another search?}
    Approval -->|Yes| Sales[MCP search for revenue]
    Approval -->|No| Stop[Decline extension and withhold answer]
    Sales --> Ratio[MCP calculation of 21 divided by 120]
    Ratio --> Review[Check references and review claims]
    Review --> Answer[17.50% with pages 2 and 7]
    Answer --> Done([END])
    Stop --> Done
```

The test follows the approval branch. The [backend comparison](eval/RESULTS.md#local-and-mcp-comparison) also exercises a declined extension.
