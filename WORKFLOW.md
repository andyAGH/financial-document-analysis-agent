# Financial Document Analysis Agent workflow

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	retrieve_documents(retrieve_documents)
	generate_answer(generate_answer)
	validate_citations(validate_citations)
	check_evidence(check_evidence)
	insufficient_evidence(insufficient_evidence)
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
