# LangGraph research workflows

[Command guide](GUIDE.md#langgraph) | [Example paths](EXECUTION_PATHS.md) | [Developer walkthrough](LESSONS.md)

Four diagrams come from compiled graphs, including the [human review variant](#autonomous-tools-with-human-review). The context and memory overview shows how the optional conversation layer wraps the autonomous graph. Dashed edges show routing choices. Use the commands below with the [LangChain environment](GUIDE.md#optional-langchain-pipeline). Graph export works offline.

## Direct retrieval

The evidence check can route to an answer, a revised search or an insufficient-evidence response.

```powershell
& $lc -m financial_research_ai.agentic graph
```

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	generate_answer(generate_answer)
	validate_citations(validate_citations)
	check_evidence(check_evidence)
	insufficient_evidence(insufficient_evidence)
	retrieve_documents(retrieve_documents)
	rewrite_query(rewrite_query)
	__end__([<p>__end__</p>]):::last
	__start__ --> retrieve_documents;
	check_evidence -. &nbsp;sufficient&nbsp; .-> generate_answer;
	check_evidence -. &nbsp;stop&nbsp; .-> insufficient_evidence;
	check_evidence -. &nbsp;retry&nbsp; .-> rewrite_query;
	generate_answer --> validate_citations;
	retrieve_documents --> check_evidence;
	rewrite_query -. &nbsp;repeat&nbsp; .-> insufficient_evidence;
	rewrite_query -. &nbsp;fresh&nbsp; .-> retrieve_documents;
	insufficient_evidence --> __end__;
	validate_citations --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Controlled tools

A report margin uses the calculator after the evidence check. User-supplied arithmetic can finish without a search.

```powershell
& $lc -m financial_research_ai.agentic graph --use-tools
```

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	generate_answer(generate_answer)
	validate_citations(validate_citations)
	check_evidence(check_evidence)
	insufficient_evidence(insufficient_evidence)
	request_margin(request_margin)
	request_tool(request_tool)
	tools(tools<hr/><small><em>__tools = search_reports, calculate_ratio</em></small>)
	collect_results(collect_results)
	__end__([<p>__end__</p>]):::last
	__start__ --> request_tool;
	check_evidence -. &nbsp;sufficient&nbsp; .-> generate_answer;
	check_evidence -. &nbsp;stop&nbsp; .-> insufficient_evidence;
	check_evidence -. &nbsp;calculate&nbsp; .-> request_margin;
	check_evidence -. &nbsp;retry&nbsp; .-> request_tool;
	collect_results -. &nbsp;calculate_ratio&nbsp; .-> __end__;
	collect_results -. &nbsp;search_reports&nbsp; .-> check_evidence;
	collect_results -. &nbsp;margin&nbsp; .-> validate_citations;
	generate_answer --> validate_citations;
	request_margin --> tools;
	request_tool -. &nbsp;stop&nbsp; .-> __end__;
	request_tool -. &nbsp;repeat&nbsp; .-> insufficient_evidence;
	request_tool -. &nbsp;execute&nbsp; .-> tools;
	tools --> collect_results;
	insufficient_evidence --> __end__;
	validate_citations --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Autonomous tools

In both autonomous variants, [guardrails](GUIDE.md#agent-guardrails) run inside the existing workflow. The final `validate_citations` node performs a separate claim review when an answer cites report passages.

Both tools remain available on each turn. The agent sees tool results before choosing another action or returning an answer for validation.

```powershell
& $lc -m financial_research_ai.agentic graph --autonomous
```

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	agent(agent)
	tools(tools<hr/><small><em>__tools = search_reports, calculate_ratio</em></small>)
	observe(observe)
	validate_citations(validate_citations)
	__end__([<p>__end__</p>]):::last
	__start__ --> agent;
	agent -. &nbsp;stop&nbsp; .-> __end__;
	agent -. &nbsp;execute&nbsp; .-> tools;
	agent -. &nbsp;finish&nbsp; .-> validate_citations;
	observe --> agent;
	tools --> observe;
	validate_citations --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Context and memory

This overview shows the data flow for [a threaded question](GUIDE.md#persistent-conversations). The offline graph command shows the inner research graph.

```mermaid
flowchart TD
    Q[Screen question and thread ID] --> L[Load conversation]
    DB[(SQLite checkpoints)] --> L
    L --> P[Prepare prompt with up to three prior exchanges]
    P --> A[Autonomous agent]
    A -->|Request tool| T[Search or calculate]
    T --> S[Keep full results in current state]
    S --> F[Select search text for the next request]
    F --> P
    A -->|Finish| V[Validate references]
    V -->|Report claims| G[Review cited claims]
    G -->|Supported| W[Save question and answer]
    G -->|Withheld| H[Keep rejected draft out of history]
    V -->|No report claims| W
    W --> DB
```

Within a question, the prompt can use shorter copies of older search results. Across questions, the agent starts with fresh evidence, calculation references and tool budgets. The SQLite conversation store is separate from both document indexes. A standard threaded run can save the withholding notice. A stopped human-review run skips the exchange. Neither stores the rejected draft as the answer.

## Autonomous tools with human review

[Run this workflow](GUIDE.md#human-review). Clarification pauses inside ToolNode. The `approve_extension` node pauses before an over-budget call. Approval routes the original request to ToolNode. Denial ends the run. Repeated requests and further extensions are blocked.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	agent(agent)
	tools(tools<hr/><small><em>__tools = search_reports, calculate_ratio, ask_human</em></small>)
	observe(observe)
	validate_citations(validate_citations)
	approve_extension(approve_extension)
	__end__([<p>__end__</p>]):::last
	__start__ --> agent;
	agent -. &nbsp;stop&nbsp; .-> __end__;
	agent -. &nbsp;review&nbsp; .-> approve_extension;
	agent -. &nbsp;execute&nbsp; .-> tools;
	agent -. &nbsp;finish&nbsp; .-> validate_citations;
	approve_extension -. &nbsp;deny&nbsp; .-> __end__;
	approve_extension -. &nbsp;approve&nbsp; .-> tools;
	observe -. &nbsp;cancel&nbsp; .-> __end__;
	observe -. &nbsp;continue&nbsp; .-> agent;
	tools --> observe;
	validate_citations --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## MCP tool execution

The compiled graph keeps the same nodes. With [MCP enabled](GUIDE.md#autonomous-agent-with-mcp), the host launches one local server per question. The adapter checks the two tool names and input schemas, then binds locally defined descriptions. Human clarification, budget approval and citation checks stay in the host.

```mermaid
sequenceDiagram
    participant H as LangGraph host
    participant G as GPT
    participant C as MCP client
    participant S as Local server
    participant D as ChromaDB
    H->>C: Start session
    C->>S: Initialize and list tools
    S-->>C: Tool definitions
    C-->>H: Approved tools
    loop While another financial tool is needed
        H->>G: Question, context and tool schemas
        G-->>H: Proposed tool and arguments
        H->>H: Check arguments, limits and required approvals
        H->>C: Execute approved request
        alt Report search
            C->>S: search_reports
            S->>D: Read indexed passages for BM25
            opt Hybrid mode
                S->>S: Embed query via OpenAI
                S->>D: Search stored vectors
                S->>S: Fuse both rankings with RRF
            end
            S-->>C: Screened hits with chunk IDs and pages
        else Ratio calculation
            C->>S: calculate_ratio
            S-->>C: Decimal formula
        end
        C->>C: Validate structured result and size
        C-->>H: Restore tool result and citation metadata
    end
    H->>G: Request final response
    G-->>H: Draft answer
    H->>H: Validate references and review cited claims
    H->>C: Close session
```

This sequence shows successful calls. A rejected contract or invalid result stops execution. The agent does not silently retry through local tools. See [security controls and regression checks](GUIDE.md#compare-local-and-mcp-workflows).

## Observing the autonomous workflow

The [live evaluation](eval/RESULTS.md#live-agent-results) exercised the autonomous graph with fixed evidence. The margin case completed eight node visits and four model replies. Two other requests stopped before entering the graph. [LangSmith tracing](GUIDE.md#optional-langsmith-tracing) is optional for individual questions. The evaluation runner records local metrics and disables automatic tracing.
