# Regulatory Retrieval Agent

The second agent in MITHAQ. For each clause of the T&C it finds the CMA provisions that **apply** to it, not just the
ones that share words with it, and says why each one was chosen. This folder also builds the knowledge base the
agent searches.

```
clause ─► 1. understand (LLM) ─► 2. retrieve (rules) ─► 3. select (LLM) ─► provisions, each with a role and a reason
           topics + queries        candidate pool          applicable ones
```

## How the agent works

([retrieval_agent.py](retrieval_agent.py), two LLM calls per clause)

1. **Understand (LLM).** Reads the clause and lists its regulatory topics; a clause often has several (e.g. fees,
   offering period, minimum size). For each topic it writes a search query in the regulations' own wording. It may
   also name up to 3 articles from a catalogue of private-fund provisions, and the item of Annex 11 (the T&C content
   checklist) that the clause corresponds to. Explicit references such as "وفقًا للمادة 76" are found by rules.
2. **Retrieve (rules).** Searches the knowledge base several ways: the clause text (vector search + reranker),
   keyword search (BM25), one search per topic query, and article-title match. The results are merged into a pool
   of 18 candidates, after any cited, named and Annex 11 provisions. Apart from articles the clause cites, only
   provisions that govern private funds can enter the pool: CMIR, the IFR parts common to all funds, IFR Part 5 and
   its annexes.
3. **Select (LLM).** Reads the most relevant paragraphs of each candidate and selects the provisions the compliance
   officer must read, each with a role (**governing**, **disclosure**, or **related**) and a one-line reason. It drops
   look-alikes, such as rules written only for public or real-estate funds, and citations whose subject does not
   match (T&Cs sometimes cite an older numbering of the IFR).

The agent does **not** judge compliance; that is the next agent's job. It returns every candidate: the selected
provisions first (with role, reason and full text), then the rest of the pool.

**Without the LLM** (no key, no credit, API error, 60 s timeout) it ranks the candidates by rules: cited articles
first, then the reranked search, with the Annex 11 item kept in the top two. The clause's log records `llm_error`.
LLM answers are cached in `output/llm_cache/` (`RETRIEVAL_CACHE=0` turns the cache off).

```python
from retriever import RegulationRetriever
from retrieval_agent import LLM, RetrievalAgent

agent = RetrievalAgent(RegulationRetriever(), llm=LLM())
out = agent.run(clause_text, title=clause_title)    # out["hits"], out["topics"], out["steps"]
```

```bash
python3 retrieval_agent.py "نص البند" --title "عنوان البند"     # with the LLM (default)
python3 retrieval_agent.py "نص البند" --no-llm                 # rules only, no API call
```

Settings in the `.env` at the repo root: `OPENAI_API_KEY`, optionally `RETRIEVAL_MODEL` (default `gpt-4o`).
`LLM_BACKEND=vllm` runs a local model on vLLM instead (default `Qwen/Qwen2.5-7B-Instruct-AWQ`).

## Results

Measured with [test_agent.py](test_agent.py) on three labelled sets: gpt-4o, temperature 0, one run each.

| Set | Plain search Hit@1 / Hit@3 / MRR | Agent Hit@1 / Hit@3 / MRR | Agent pool recall |
|---|---|---|---|
| BlomInvest IPO Fund T&C (33 clauses) | 0.73 / 0.91 / 0.84 | **0.85 / 1.00 / 0.92** | 0.96 |
| Knowledge-base queries (36) | 0.89 / 0.97 / 0.93 | **0.94 / 0.97 / 0.96** | 0.99 |
| Mulkia fund T&C (37 clauses, not used for tuning) | 0.51 / 0.78 / 0.66 | **0.76 / 0.95 / 0.86** | 0.96 |

- **Hit@k:** a correct provision is among the first k. **MRR:** how high the first correct one is ranked.
  **Pool recall:** share of the expected provisions that reach the candidate pool, before the LLM selects.
- One clause is about 3 percentage points, so differences below 0.03 are within noise.
- Retrieval takes about 3.6 s per clause (8 clauses in parallel), about 4 minutes for a 50–80 clause T&C.
- Full tables, ablations and timing: [output/10_report_tests/REPORT_TABLES.md](../output/10_report_tests/REPORT_TABLES.md).

**About the labels.** Each clause's expected provisions were labelled by hand at article level, by one person. The BlomInvest set was
also used to tune the agent's prompts; Mulkia was not, so it is the fairest measure. Known label issues are listed,
not changed, in `docproc/testset/eval/label_audit.md`. The test T&Cs and their labels stay out of the repo.

### Tuning: search depth and pool size

Chosen on the three sets with the rule-based lists only (no LLM). Share of the expected articles that reach the pool:

| Search depth (pool 14) | BlomInvest | KB queries | Mulkia |
|---|---|---|---|
| 10 | 0.889 | 0.969 | 0.824 |
| **20** | **0.914** | **0.980** | **0.869** |
| 30 | 0.864 | 0.958 | 0.784 |

At depth 30, weaker results crowd the right articles out of the merged pool. At depth 20, pools of 14 / 16 / 18 / 20
reach 0.914 / 0.914 / 0.934 / 0.949 (BlomInvest) and 0.869 / 0.892 / 0.905 / 0.914 (Mulkia). A pool of 18 keeps most of
the gain with about 10% fewer tokens than 20. Reranking the top 40 instead of 20 was tried and rejected: +0.036 on
BlomInvest but −0.004 on the KB queries and −0.022 on Mulkia.

## The knowledge base

Built from the official CMA PDFs by `python3 run_all.py` (steps 3–12). The result is in the repo, so this is needed
only when the regulations change.

| Source | Pages | Articles | Annexes | Chunks |
|---|---|---|---|---|
| Investment Funds Regulations (amended 2025-11-24) | 181 | 113 | 14 | 238 |
| Capital Market Institutions Regulations (amended 2026-01-07) | 111 | 99 | 11 | 142 |
| Corporate Governance Regulations (amended 2023-01-18) | 65 | 95 | 1 | 109 |
| Simplified Investment Funds Instructions (2026-03-02) | 17 | 31 | 3 | 35 |

| Step | File | What it does |
|---|---|---|
| Extract | [extract.py](extract.py) | Reads the PDFs glyph by glyph. Standard tools reverse the Arabic ligatures in these PDFs (`املالية` instead of `المالية`); this fixes them and the direction of numbers and Latin text. |
| Clean | [clean.py](clean.py) | Normalises the text and removes covers, tables of contents and page numbers. Footnotes are kept: in the governance regulations they mark a provision as guidance or binding. |
| Structure | [structure.py](structure.py) | Builds document → part → chapter → article / annex → paragraphs, checked against each document's table of contents (338/338 articles, 29/29 annexes). |
| Chunk | [chunk.py](chunk.py) | Never crosses an article; at most 300 words, split at paragraph boundaries; each chunk starts with its title path. Annexes 1 and 11 are split per item. |
| Embed and store | [embed_and_store.py](embed_and_store.py) | BGE-M3 vectors (1024-d) in a Chroma store (`output/chroma_db/`), with metadata such as `fund_scope`, used to keep the private-fund provisions only. |
| Search | [retriever.py](retriever.py) | Vector, BM25 or hybrid search, the private-fund filter, and reranking with `bge-reranker-v2-m3`. |
| Test search | [test_retrieval.py](test_retrieval.py) | Search quality on the 36 knowledge-base queries (`eval/retrieval_queries.json`). |

## Tests

```bash
python -m pytest tests -q                              # the agent's logic with a stand-in LLM, no API call
python3 test_agent.py --mode bm25                      # evaluation logic, no models and no API call
python3 test_agent.py --llm --sets blom kb mulkia      # the real evaluation (uses the API)
```
