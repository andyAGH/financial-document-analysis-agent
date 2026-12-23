# Research execution paths

These diagrams were recorded from the compiled research graph with simulated search and model responses. Dashed links show routing decisions. Each numbered box represents one visit.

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
