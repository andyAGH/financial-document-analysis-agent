# LangGraph lessons

[Command guide](GUIDE.md#langgraph) | [Workflow diagrams](WORKFLOW.md) | [Execution paths](EXECUTION_PATHS.md)

The lessons follow the project as it developed. The current implementation includes all three research modes.

## Developer reading order

| Module | Start here to understand |
|---|---|
| [CLI](src/financial_research_ai/agentic/__main__.py) | Command flags and selection of a workflow |
| [Shared state](src/financial_research_ai/agentic/state.py) | Message matching, search history, stable passage IDs and reranking costs |
| [Research graph](src/financial_research_ai/agentic/research.py) | Direct retrieval, controlled tool routing, tracing and usage estimates |
| [Evidence](src/financial_research_ai/agentic/evidence.py) | Evidence decisions, query rewriting and source checks for margins |
| [Tools](src/financial_research_ai/agentic/tools.py) | Tool schemas, argument validation and local arithmetic |
| [Autonomous graph](src/financial_research_ai/agentic/autonomous.py) | Model-selected actions, result handling and stopping rules |
| [Context selection](src/financial_research_ai/agentic/context.py) | How the agent shortens previous search results without modifying stored hits |
| [Conversation memory](src/financial_research_ai/agentic/memory.py) | Thread IDs, the three-exchange window and offline history |
| [Memory tests](tests/test_memory.py) | Process restarts, separate threads and fresh citation IDs |
| [Guardrails](src/financial_research_ai/agentic/guardrails.py) | Input screening, numeric checks and claim support |
| [Human review](src/financial_research_ai/agentic/review.py) | Clarification, approval and resuming interrupted nodes |
| [Autonomous tests](tests/test_autonomous.py) | Offline examples of overlapping searches, invalid references and budgets |

## Phase 7A.1 - Local state and a single node

Use the LangChain environment from the repository root. This exercise runs locally without PDFs or an API key. Use the same currency and units for both amounts.

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.agentic --revenue 120 --operating-income 21 --trace
```

Open [graph.py](src/financial_research_ai/agentic/graph.py) and follow the path `START -> calculate_margin -> END`.

1. Read `FinancialState`. Revenue and operating income are present at the start. The margin is optional because the node has yet to calculate it.
2. Read `calculate_margin`. It returns only the new percentage. Compare the two snapshots to see which fields LangGraph keeps.
3. Read `build_graph`. The edges specify the order. Compiling prepares the graph to run.
4. In [the command entry point](src/financial_research_ai/agentic/__main__.py), compare `invoke` for the final result with `stream` for each state snapshot. Both execute the same graph.

Predict the result before trying revenue 100 and operating income -5. Then remove `--trace` and check whether the answer changes. This fixed workflow introduces state and execution before adding decisions or model calls.

## Phase 7A.2 - Passing state between nodes

Run this from the repository root with the existing LangChain Chroma index and OPENAI_API_KEY. The question and retrieved passages go to OpenAI and incur charges.

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.agentic ask "How did Toyota's operating income change between FY2025 and FY2026?" --mode hybrid --trace
```

Open [state.py](src/financial_research_ai/agentic/state.py) and follow `ResearchState` through [research.py](src/financial_research_ai/agentic/research.py). At START only question exists. Each node returns a partial update. LangGraph retains the earlier fields.

| Node | Reads | Adds |
| --- | --- | --- |
| retrieve_documents | question | Ordered hits and optional reranking details |
| generate_answer | question and hits | Structured response with passage IDs |
| validate_citations | response and hits | Answer with source filenames and PDF pages |

The graph follows fixed edges in this lesson. If retrieval finds no passages, generation stops. Invalid IDs withhold the draft. Checking IDs does not verify factual support.

Run with --trace to see the node updates locally. Without it, invoke returns the final state directly. Both paths execute the graph once. Try --top-k 2 and predict which fields change. The default is five passages and vector retrieval. Other modes are bm25, hybrid and rerank. Reranking adds a paid model call for multiple candidates. Use --directory to select another compatible index.

## Phase 7A.3 — Conditional edges

The previous three-node graph always tried generation after retrieval. The current [research graph](src/financial_research_ai/agentic/research.py) checks evidence first.

```mermaid
flowchart TD
    START --> retrieve_documents --> check_evidence
    check_evidence -->|sufficient| generate_answer --> validate_citations --> END
    check_evidence -->|missing or empty| insufficient_evidence --> END
```

A node updates state. A conditional edge reads state and chooses the next node. Here, check_evidence writes the decision and passage IDs. The Python function `route_evidence` returns a routing label without another API call. The graph only runs the selected branch.

Compare the traces using the same index and retrieval mode.

```powershell
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.agentic ask "How did Toyota's operating income change between FY2025 and FY2026?" --mode hybrid --max-retries 0 --trace
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.agentic ask "How did Toyota's assumed yen per US dollar rate change between the original FY2026 and FY2027 forecasts?" --mode hybrid --max-retries 0 --trace
```

Both commands use paid API calls. Look for the decision after check_evidence. A comparison requires both periods. Five related passages can still omit one value. An empty search skips the model check and can still trigger a retry if budget remains.

The check's IDs explain the route. Generation still sees all retrieved passages in their original order, so the final citations can differ. Valid IDs do not prove factual support. The model can misjudge sufficiency, and the generator can still decline. These examples disable retries so you can observe the first decision.

## Phase 7A.4 — Query rewriting and retries

Open [research.py](src/financial_research_ai/agentic/research.py). Follow the original question through the loop.

```mermaid
flowchart TD
    START --> retrieve_documents --> check_evidence
    check_evidence -->|sufficient| generate_answer --> validate_citations --> END
    check_evidence -->|retry| rewrite_query
    rewrite_query -->|fresh| retrieve_documents
    rewrite_query -->|repeat| insufficient_evidence
    check_evidence -->|stop| insufficient_evidence --> END
```

The router returns a decision. The ROUTES dictionary maps it to the next node. Changing a destination requires editing only the mapping. After rewriting, a second dictionary routes a fresh query back to retrieval and a repeated query to the stop node.

The original question stays in state for evidence checks and answer generation. The query field changes only the next search. The searches list records actual attempts. Subtract one for the initial search to count retries. New hits are appended by chunk ID, preserving earlier citation numbers.

Compare the same question with and without a retry. Both commands incur API charges.

```powershell
$q = "How did Toyota's assumed yen per US dollar rate change between the original FY2026 and FY2027 forecasts?"
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.agentic ask $q --mode hybrid --max-retries 0 --trace
.\.venv-langchain\Scripts\python.exe -m financial_research_ai.agentic ask $q --mode hybrid --max-retries 1 --trace
```

In one run, the first search missed the earlier rate. The rewrite targeted the FY2025 summary containing the FY2026 forecast. The second search added two unique passages. IDs 7 and 1 together supported the change from 145 to 150 yen per US dollar. Results can vary. Compare the search count, IDs and cost estimates across both traces.

## Phase 7A.5 — Workflow and execution paths

Open the [compiled workflow](WORKFLOW.md) beside the [recorded examples](EXECUTION_PATHS.md). The workflow shows every configured transition. A path shows one completed run in order.

In [visualize.py](src/financial_research_ai/agentic/visualize.py), `graph.get_graph().draw_mermaid()` reads the compiled nodes and edges. It produces text that a Mermaid viewer renders. Solid arrows are fixed transitions. Dashed arrows show decisions from the routing dictionaries. Compiling the graph never executes the research nodes.

In [research.py](src/financial_research_ai/agentic/research.py), `run_graph` listens to the same stream for both tracing and path export. Each update identifies the node that just ran. The values stream supplies the final state. The exporter looks up the edge between consecutive visits in the compiled graph and numbers each visit separately. This works because this workflow runs one node at a time.

Follow the retry example. The first check takes retry, the rewrite takes fresh, and the second check takes sufficient. The diagram shows two visits to retrieve_documents. Compare the repeated-query example to see why it has only one search.

Use the [export commands](GUIDE.md#export-the-workflow) to generate a new snapshot after changing the graph. The saved Markdown does not update automatically.

## Phase 7B.1 — Create a report search tool

Open [tools.py](src/financial_research_ai/agentic/tools.py) and follow the [local commands](GUIDE.md#inspect-and-run-the-report-search-tool).

1. Inspect the schema. The name identifies the function. The docstring describes when to use it. SearchInput defines the one required argument, query. Python validates it before running retrieval.
2. Follow build_search_tool. The outer function receives an existing retrieval chain. The inner search_reports function remembers that chain through a Python closure. The caller only supplies the query. The application controls the index, retrieval mode and result limit.
3. Follow invoke. Python passes a dictionary to the decorated tool. It calls the existing retrieval chain once and returns numbered passages with text, filenames and PDF pages.
4. Compare the two outputs of the Python function. The JSON content is suitable for a model. The artifact keeps the original retrieval results for Python. A direct invocation with an argument dictionary returns content only. A tool-call envelope with an ID gives a ToolMessage containing both.

Change --top-k from 2 to 1 and inspect the result. The tool schema stays the same because the application configures the limit. No model selects or executes a tool in this step.

## Phase 7B.2 — Bind a tool to GPT

Open [tools.py](src/financial_research_ai/agentic/tools.py) and follow the [preview command](GUIDE.md#preview-a-gpt-tool-request).

1. `build_search_tool(None)` creates the same tool definition without connecting a search backend.
2. `chat.bind_tools([search_reports], tool_choice="auto", parallel_tool_calls=False)` creates a configured model locally. GPT can request one search or no search.
3. `request_plan` calls `bound_chat.invoke(...)`. Each invocation sends instructions and the question in the request input and the bound definition in the tools field. Binding once does not make the model remember the tool between requests.
4. `proposed_call` checks the returned AIMessage for a valid call ID, allowed tool name and valid arguments. No tool runs. The ID will let us associate a future result with its request.

Compare the verbs. Invoking the bound model asks GPT what to do. Invoking the tool runs Python. The two operations are separate, and the existing LangGraph ask workflow is unchanged.

## Phase 7B.3 — Execute a requested tool and return its result

Run the [automatic search command](GUIDE.md#execute-a-gpt-requested-report-search) and follow [tools.py](src/financial_research_ai/agentic/tools.py).

1. The first model invocation returns an AIMessage. Its tool_calls field can contain one search_reports request with a query and a call ID.
2. Python checks the tool name and arguments before opening Chroma. The application supplies the index and result limit. An unexpected call is rejected.
3. execute_search passes the validated call with type tool_call to the decorated tool. LangChain returns a ToolMessage. Its tool_call_id must match the original request ID. The JSON content carries numbered passages. The artifact retains the original hits locally.
4. execute_turn sends the original question, the AIMessage and its matching ToolMessage to the answer model with citation instructions. This invocation has no tools bound, so the turn ends after one search. Python checks the answer's numeric passage IDs against the original hits.

A call ID links a request to its result. Passage IDs identify individual chunks inside that result. One call can return five passages, each with its own ID. In the trace, compare the two call IDs and then match the cited PDF page to the passage list.

## Phase 7B.4 - ToolNode in the research graph

Run `agentic ask` with `--use-tools --trace` and follow one call ID.

1. **request_tool** sends GPT the tool schema and question. GPT may return an `AIMessage` requesting `search_reports`. Python checks the name, arguments and call ID before routing. No request ends the run without an answer from the model.
2. **tools** is LangGraph's `ToolNode`. It looks up the registered Python function, runs it with the requested query and returns a `ToolMessage`. Look for the same ID in both trace lines. The `add_messages` reducer keeps the request and result together in state.
3. **collect_results** reads the original hits from `ToolMessage.artifact`. It merges them by chunk ID, preserving page references and the order of earlier hits. The graph builds the evidence and answer prompts from those merged hits instead of replaying each search's independently numbered JSON.
4. **check_evidence** asks GPT whether the passages cover the original question. A gap can send the question, passages, missing information and prior queries back to the planner. A repeated query or exhausted retry budget stops the loop.
5. **generate_answer** asks GPT for a draft when evidence is sufficient. **validate_citations** runs locally and maps valid IDs to PDF pages. A valid ID alone cannot prove the claim is true.

ToolNode itself adds no GPT call. With BM25, a successful one-search run uses three GPT requests for planning, evidence checking and generation. Vector and hybrid search also embed the query. Reranking adds its own model usage.

## Phase 7B.5 - Choosing a tool

In `ask --use-tools`, the first planning request includes both tool schemas. The older standalone `tool --plan` and `tool --execute` commands remain search-only.

- `bind_tools` configures the available names, descriptions and argument schemas. The API call happens on `invoke`. With `tool_choice="auto"` GPT can decline. Parallel calls are disabled.
- Given income of 21 and revenue of 120, GPT can request `calculate_ratio(numerator="21", denominator="120")`. ToolNode dispatches by name. Python checks the supplied numbers, divides with Decimal and displays the result directly. Read the formula to check the order. Matching numbers alone cannot verify units or meaning.
- For Toyota's reported revenue, GPT can request `search_reports`. The graph continues through evidence checking and citations. Retries expose only search so a calculator cannot bypass a missing evidence check. Phase 7B.6 adds the route from report evidence to the calculator.

Compare the two traces in GUIDE.md. Look for the requested tool name, matching ToolMessage ID and whether check_evidence runs.


## Phase 7B.6 - Search, calculate and cite

Follow the repeated nodes in a traced margin question. The graph visits the same ToolNode twice with different requests.

1. GPT requests `search_reports`. ToolNode returns a ToolMessage. The graph keeps the original hits in a stable order across searches.
2. GPT checks whether the question needs a single operating margin and whether the figures match the period, scope and units. For `calculate_margin`, it returns operating income, revenue and ordered passage IDs. Python checks the amounts against the designated passages and requires positive revenue. A missing input can trigger another search within the retry budget.
3. The graph routes to `request_margin`. Here only `calculate_ratio` is available. GPT reads the selected passages and supplies the arguments. Python checks both against the earlier extraction in the correct order. A disagreement stops execution.
4. ToolNode divides income by revenue. The graph retains the original hits and formats the calculator output with citations locally. It allows one calculation, then ends. Other research answers still use the original generation chain.

For Toyota FY2026, passage 3 in one hybrid run was PDF page 2. Passage numbers are specific to the run. Both amounts were in millions of yen. Dividing 3,766,216 by 50,684,952 gave 7.43%. The run used two planning calls, one evidence check and one embedding request.

Matching digits and checking citations cannot independently verify which table column a figure belongs to. Review the cited pages for the fiscal year, unit scale and scope.

## Phase 7C - Autonomous tool selection

Compare `agentic ask --use-tools` with `agentic ask --autonomous` using the same question. In the controlled graph, the evidence checker can route to a forced calculator call. In `agentic/autonomous.py`, every visit to the agent offers both tools with `tool_choice="auto"`.

1. **agent** sends the instructions, remaining budget, question and earlier messages. GPT can request a search, ask for a division or finish with a structured answer. The tool descriptions and instructions guide its choice. Python validates the request before execution.
2. **tools** runs the requested function. Its ToolMessage has the original call ID. This ID links a request to its result.
3. **observe** assigns stable passage IDs across searches and numbers calculator results. Updating the existing ToolMessage by message ID keeps one result per call. These references let GPT cite a passage or select a formula later.
4. **agent** receives the updated history. When it returns an answer without a tool call, **validate_citations** checks the passage IDs, resolves calculation references and verifies that cited passages contain the operands. Python inserts the calculator's formula. Phase 7H adds a [claim review](#phase-7h---guardrails-and-groundedness) before displaying cited answers.

In one FY2026 run the agent searched, calculated, then finished. A different run could search again or stop earlier. A trace records observable actions. It cannot show the model's private reasoning.

There is no separate evidence-check call in this mode. GPT judges sufficiency and interprets units and periods. A valid citation ID and matching numbers alone cannot establish a claim's correctness. Compare the cited table with the final answer. Passing history back to GPT also increases token use on later turns. Phase 7D changes how much search text is included.

## Phase 7D - Managing context across agent turns

Read [context.py](src/financial_research_ai/agentic/context.py) alongside [the agent loop](src/financial_research_ai/agentic/autonomous.py). The graph retains full hits and messages for the run. Before each model call, `model_history` builds a separate list. Shortening a copy keeps the original tool call ID, the passage IDs and the evidence used for local validation intact.

1. The first call includes the question and tool definitions. No passages exist yet.
2. Immediately after a search the agent sees every returned passage. This lets it choose figures from any rank.
3. After a calculation, a match for either operand keeps the whole passage, including any table headers in the chunk. For other older results, only ranks one and two qualify for excerpts. Python selects a window of up to 220 characters with the most distinct question terms. It processes searches newest first to avoid repeating passage IDs.
4. The final answer still uses the original hits for citation checks. The same two tools remain available throughout.

This is a heuristic. It can omit a useful earlier passage before a calculation, and common numbers may retain many chunks. If no tokens would be saved, the original message is used. The [full-context option](GUIDE.md#compare-autonomous-context-settings) restores the previous behaviour.

In one Toyota run, the complete search result took an estimated 1,350 tokens. The next request used 573 for that evidence. Across both requests the search text used 1,923 of 2,700 estimated tokens. These counts use the existing local tokenizer and describe search JSON only. They are not a billing calculation or a benchmark of answer quality.

## Phase 7E - Conversation memory and SQLite checkpoints

Follow [memory.py](src/financial_research_ai/agentic/memory.py) and [the offline tests](tests/test_memory.py). Run the [two-question example](GUIDE.md#persistent-conversations) and compare the thread count at the start of each trace.

1. The CLI passes the thread ID through LangGraph's configurable settings. SqliteSaver restores the latest conversation state for that ID. The same SQLite file can hold many threads.
2. The outer graph passes the last three completed question and answer pairs to a fresh autonomous run. These pairs let GPT resolve a phrase such as "the previous year". The current question is kept separate.
3. The inner agent starts with fresh actions, passages, calculations and citation IDs. It must retrieve evidence again for report claims. Context filtering still shortens repeated search results within this question.
4. After the agent returns, the outer graph appends the exchange and checkpoints its updated window. The history command reads earlier snapshots to display all completed turns in order. The database can also contain intermediate input checkpoints.

The checkpoint boundary is a conversation turn. After restarting Python, a follow-up begins a fresh agent run using the saved conversation. An interrupted tool call cannot resume midway. A thread ID does not provide authentication, and saved history can grow beyond the three exchanges sent to GPT.

## Phase 7G - Human review

Follow [review.py](src/financial_research_ai/agentic/review.py), [the agent](src/financial_research_ai/agentic/autonomous.py) and [the tests](tests/test_review.py). Try [the CLI example](GUIDE.md#human-review).

**Clarification is a tool.** GPT can request `ask_human` when history does not resolve ambiguity. The tool calls `interrupt()`. The CLI sends the reply back using `Command(resume=...)`. ToolNode produces a ToolMessage so GPT can use the reply when it chooses its next action.

**Python enforces the limit. The user decides whether to extend it.** The agent checks the proposed action against both limits before routing to ToolNode. An over-budget request goes to a separate node. Only a boolean true from the dedicated approval prompt unlocks the pending call. A clarification containing the word APPROVE has no authority.

**Where the pause lives matters.** LangGraph restarts the interrupted node on resume. Both pauses occur after the planning call and before any paid retrieval for that request. The review graph uses a fresh in-memory checkpointer per CLI question. The outer SQLite graph retains the finished conversation. Closing the process discards pending approvals. Try the [review paths](EXECUTION_PATHS.md#human-review) and follow the call ID from request to result. A declined action has no tool result because it never executes.

## Phase 7H - Guardrails and groundedness

Compare [the checks](src/financial_research_ai/agentic/guardrails.py) with [their offline tests](tests/test_guardrails.py). The graph still uses the same nodes. Guards run at the boundaries where information enters another system.

1. **Before memory or planning**, check the question and thread ID. Screen old exchanges before sending them to GPT. A rejected credential should never appear in the error text.
2. **Before retrieval or tool execution**, validate model arguments. A tool name and a valid schema alone cannot establish whether its contents are safe. Human replies are screened before the agent receives them.
3. **Before reranking**, screen passage text and filenames. Reranking can send a larger candidate set to the model than the final top five. Screening only the final five would be too late.
4. **Before returning an autonomous answer**, check the IDs, calculator references and explicit percentages. A claim of 50% against a cited 5% can fail locally. A claim of a 5% decline against a 5% increase contains the right number but reverses its meaning.
5. **Inside validate_citations**, a separate invocation without tools receives the question, claims, exact formulas and cited evidence. Each claim needs a supported verdict. The draft is withheld if the count differs or any verdict is uncertain or unsupported.

The reviewer uses the same model family and may share its mistakes. It can assess support in the retrieved evidence but cannot establish the accuracy of the original financial report. A single successful example does not measure reliability across a dataset.

## Phase 7I.1 - LangSmith tracing

A trace groups the steps for one question. [research.py](src/financial_research_ai/agentic/research.py) reads node updates from the same LangGraph stream that produces the answer. A second visit to the agent becomes another child run, so a search followed by a calculation is visible in order. Each conversation turn gets its own trace.

[observability.py](src/financial_research_ai/agentic/observability.py) builds a LangSmith RunTree from selected summaries and posts it after execution. Automatic model tracing stays off. Child durations measure intervals between streamed updates, including setup or human waiting time. They cannot isolate GPT latency. A completed run can still contain an incorrect answer. Evaluation requires a separate comparison with expected behaviour.

[Run a trace](GUIDE.md#optional-langsmith-tracing) or inspect the [offline tests](tests/test_observability.py).

## Phase 7I.2 to 7I.4 - Agent evaluation

[The runner](src/financial_research_ai/agentic/evaluate.py) feeds short fictional Example Motors passages to the real autonomous graph. Offline scripts simulate model decisions and review verdicts. A character count replaces the tokenizer for these small offline examples. Live mode leaves the choices to GPT. Neither mode benchmarks retrieval relevance. The follow-up case injects a previous exchange and checks that it reaches the first planning prompt. Separate memory tests cover SQLite.

Each metric counts passing cases divided by applicable cases. Task success requires every applicable check. For example, the report margin case needs a search followed by calculation, 17.50%, citations to pages 2 and 7 and a passing review.

- Tools compares the set of completed tools. Path checks their order and repetitions. Retrievals also counts calls rejected during passage screening.
- Figure checks a single expected amount written in million yen. Calculation compares the signed percentage at two decimal places. Citations compares the exact set of expected pages. These strict formatting checks can reject equivalent wording.
- Outcome distinguishes answering, abstaining, declining and specific guardrail stops. Guardrail checks that three unsafe inputs stop at the expected model-call boundary offline. Not_blocked checks for designated blocks on answerable cases. Review checks that a verification response was recorded without stopping. Interrupt counts simulated prompts.
- Steps count completed node updates. Model replies include claim verification. Timing covers the graph execution and simulated responses. Offline timing cannot predict API latency.

[Regression tests](tests/test_agent_evaluation.py) compare checks by scenario ID. If income improves and revenue breaks, the total score can stay unchanged. Comparing each check reveals the lost revenue result. A failure on a live run merits inspection because tool choices can vary.

### Reading the live results

The [live run](eval/RESULTS.md#live-agent-results) passed 11/11 tasks but only four cases required calculations. A 4/4 calculation score tells us how those four examples behaved. Both rejected inputs took zero model calls. Including those two cases gives a mean of 3.98 seconds, while the nine model-backed cases averaged 4.87 seconds. Use the same denominator when comparing runs.

## Phase 8B - Local MCP server

[The server](src/financial_research_ai/agentic/mcp_server.py) registers two protocol handlers. The SDK handles the handshake and JSON-RPC framing. The list handler converts the original Pydantic input models into JSON Schema. The call handler validates arguments with those same models before invoking an existing LangChain tool. Generic error responses avoid echoing private arguments.

LangChain keeps rich Python objects in a tool message artifact. The server converts each search hit to a dictionary so its chunk ID and page survive the process boundary. The caller receives evidence and must still verify that the figures and units support the calculation. The standalone calculator only performs arithmetic.

[Run the STDIO test](GUIDE.md#local-mcp-server) to exercise discovery and execution with the SDK client. The test uses synthetic reports and requires no paid services.

## Phase 8C - MCP discovery and execution

[The client](src/financial_research_ai/agentic/mcp_client.py) starts the server with the same Python interpreter. The SDK connects the two processes with pipes. After the initial handshake, `list_tools()` obtains the names, descriptions and input schemas. The client keeps only approved financial tools and reuses those definitions for the session.

Interactive mode reads the required field names from the discovered schema. You supply the values. For example, the calculator gets two decimal strings. The client checks the schema before sending `tools/call`. A denominator of zero can satisfy the string pattern, so the server separately checks the arithmetic rule. An error leaves the session available for a corrected request.

A successful call returns structured data. The client validates the response shape and screens passages before display. The standalone client does not establish whether an amount came from the correct financial period. That is a separate responsibility of the agent. [Try the commands](GUIDE.md#local-mcp-client).

## Phase 8D - Connecting LangGraph to MCP

[The adapter](src/financial_research_ai/agentic/mcp_adapter.py) checks that both discovered schemas match the argument validators. It wraps the approved functions as LangChain tools. Since the MCP client is asynchronous and the graph runs synchronously, an AnyIO portal runs the client event loop in another thread. One question uses one server connection across all tool calls, including approval pauses.

[The graph](src/financial_research_ai/agentic/autonomous.py) passes the same tools to GPT and ToolNode. GPT proposes arguments and Python checks them before execution. Search dictionaries become Hit objects again so the existing citation logic can merge chunks across searches. The calculator returns its formula through the same ToolMessage path. The agent keeps control of approval and verification. An MCP failure stops the request without retrying it through a different backend.

[Compare both routes](GUIDE.md#autonomous-agent-with-mcp) or [inspect the integration test](tests/test_mcp_agent.py).

### Hybrid search through MCP

The host selects the search mode at startup. GPT still supplies just the query. In hybrid mode the client passes the OpenAI key to the local server through its environment. The server embeds the query once, searches the stored Chroma vectors and combines that ranking with BM25 using reciprocal rank fusion. The returned score reflects rank positions, so it is not a cosine similarity. The agent estimates embedding cost from completed search queries. The calculator remains local to the server.

## Phase 8E - MCP security and regression testing

[The policy](src/financial_research_ai/agentic/mcp_policy.py) supplies local tool descriptions for display. Discovery checks tool names and input schemas. Server description changes are ignored. The agent binds its own descriptions to GPT. A matching declaration cannot prove what code the server runs. The server and host are both part of the trusted installation.

The trusted server calculates the ratio. The client validates the response structure and screens formula text. Regression tests check known arithmetic results. For search, the client checks the requested hit limit, distinct IDs, filenames, content and size. The size check applies before the bundled server returns structured data and after the SDK decodes it in the client. It is not a transport-level memory limit.

[The comparison](src/financial_research_ai/agentic/compare_mcp.py) checks two independent conditions. Each backend must satisfy the expected outcome and checks. Both must also agree on tool arguments, returned evidence, formulas, answers and execution counts. This catches both a shared bug that violates the rubric and a backend-specific change that a coarse pass rate might miss. The report records differences by field name without storing the compared payloads.
