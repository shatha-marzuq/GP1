# Orchestrator (LangGraph)

Connects the document processing (OCR) agent and the regulatory retrieval agent (vector DB) into one fixed pipeline.
Every clause is searched in its own parallel branch.

```
extract (docproc) ─► segment (segmentation.py) ─► retrieve × N (retriever.py or retrieval_agent.py) ─► collect
        └────────────────┴──► failed
```

The output is every clause (with its pages) plus the top-k CMA regulations retrieved for it.
Compliance verification and the report are later phases and are not in this graph.

| File | What it does |
|---|---|
| `graph.py` | The graph: nodes, edges, parallel fan-out with `Send`, collected output |
| `state.py` | The shared state that travels through the graph |
| `stubs.py` | Stand-in retriever (no BGE-M3 model, no Chroma store) |
| `run.py` | Command-line runner |

## Run

```bash
cd backend
pip install -r orchestrator/requirements.txt
python -m pytest orchestrator/tests -q                              # graph behaviour with a stand-in retriever
python -m orchestrator.run ../docproc/testset/test7.docx --stub     # real OCR + segmentation, stand-in retrieval
python -m orchestrator.run terms.pdf                                # default: segmentation agent + retrieval agent, with their LLM steps (OPENAI_API_KEY in .env)
python -m orchestrator.run terms.pdf --no-llm                       # both agents, rule-based steps only (no API call)
python -m orchestrator.run terms.pdf --seg-rules                    # rule-based segmentation instead of the segmentation agent
python -m orchestrator.run terms.pdf --plain --mode hybrid -k 5     # plain search instead of the retrieval agent
```

Writes `retrieval.json` (git-ignored: it holds the clauses of the T&C you ran).
