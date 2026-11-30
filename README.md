# MITHAQ · ميثاق

**AI-assisted compliance review of Saudi private-fund Terms and Conditions against the Capital Market Authority (CMA) regulations.**

A compliance officer uploads a fund's Terms and Conditions (T&C) as PDF or Word. MITHAQ reads the document, splits it
into clauses, and finds for each clause the CMA provisions that apply to it, with the reason each one was chosen.
The officer then reviews each clause next to the regulations, without searching the regulations by hand.

**Scope:** private (and simplified) investment funds. The knowledge base covers the Investment Funds Regulations (IFR),
the Capital Market Institutions Regulations (CMIR), the Simplified Investment Funds Instructions (SIFI) and the
Corporate Governance Regulations. Retrieval is limited to the provisions that govern private funds.

## How it works

```
 T&C file ─► Document Processing Agent ─────────────────► Regulatory Retrieval Agent ─► clauses + their regulations
 (PDF/Word)   1. extraction: text + OCR (docproc/)          one run per clause,            (web interface)
              2. segmentation: clauses, checked by LLM      in parallel
                 (backend/)                                 (pipeline/)
            └──────────────────── orchestrated with LangGraph (backend/orchestrator/) ────────────────────┘
```

| Agent | What it does | Read more |
|---|---|---|
| **Document Processing Agent** | Turns the uploaded file into clean text with page numbers (OCR for scanned pages), then splits it into the T&C's real clauses. Its LLM checks the split and fixes it. | [backend/README.md](backend/README.md), [docproc/mithaq_docproc/README.md](docproc/mithaq_docproc/README.md) |
| **Regulatory Retrieval Agent** | For each clause, its LLM works out the regulatory topics, the rules search the CMA knowledge base, and the LLM selects the provisions that apply, each with a role and a reason. | [pipeline/README.md](pipeline/README.md) |
| **Compliance Verification Agent** | *Next phase:* judge each clause as compliant, violation, or needs review, with quotations. | |

Both agents use an LLM by default. If the LLM cannot be reached (no API key, no credit left, server down), they
continue with their rule-based steps, so a review always completes.

## Results

Retrieval accuracy on three labelled sets (Hit@1: the first provision returned is a correct one; MRR: how high the
first correct provision is ranked).

| Set | Plain vector search Hit@1 / MRR | Regulatory Retrieval Agent Hit@1 / MRR |
|---|---|---|
| BlomInvest IPO Fund T&C, 33 clauses | 0.73 / 0.84 | **0.85 / 0.92** |
| Knowledge-base queries, 36 | 0.89 / 0.93 | **0.94 / 0.96** |
| Mulkia fund T&C, 37 clauses (not used for tuning) | 0.51 / 0.66 | **0.76 / 0.86** |

One review takes about **4 minutes** for a 22–35 page T&C (50–80 clauses) on an Apple M5 laptop, most of it in
retrieval. Full tables and method: [output/10_report_tests/REPORT_TABLES.md](output/10_report_tests/REPORT_TABLES.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r docproc/mithaq_docproc/requirements.txt -r pipeline/requirements.txt \
            -r backend/orchestrator/requirements.txt -r interface/requirements.txt

# the agents' LLM (the .env file is git-ignored)
echo "OPENAI_API_KEY=sk-..." >> .env

# web interface → http://127.0.0.1:8000
cd interface && python app.py
```

| Command | What runs |
|---|---|
| `python app.py` | Both agents with their LLM steps (default) |
| `python app.py --no-llm` | Both agents with their rule-based steps only, no API call |
| `python app.py --seg-rules` | Rule-based segmentation instead of the segmentation agent |
| `python app.py --retriever full \| bm25 \| stub` | Plain search \| lexical search only \| stand-in (no models) |
| `cd backend && python -m orchestrator.run terms.pdf` | One file from the command line → `retrieval.json` |

- The first run downloads the embedding model and the reranker (about 4.5 GB). After that, `HF_HUB_OFFLINE=1` works.
- OCR of scanned files needs Tesseract, and Surya is recommended: see the [docproc README](docproc/mithaq_docproc/README.md).
- Accounts, database and email settings are described in [interface/README-ar.md](interface/README-ar.md) (Arabic).
- The vector store is in the repo (`output/chroma_db/`), so the knowledge base needs rebuilding only when the
  regulations change.

## Repository layout

| Path | Contents |
|---|---|
| [`docproc/`](docproc/mithaq_docproc/) | Document Processing Agent, step 1: extraction and OCR |
| [`backend/`](backend/) | Document Processing Agent, step 2: segmentation (rules + LLM agent) |
| [`backend/orchestrator/`](backend/orchestrator/) | LangGraph pipeline that connects the agents |
| [`pipeline/`](pipeline/) | CMA knowledge base (extraction → vector store) and the Regulatory Retrieval Agent |
| [`interface/`](interface/) | Web app (FastAPI, Arabic RTL): accounts, upload, live progress, results |
| [`output/`](output/) | Knowledge-base artefacts, Chroma vector store, evaluation reports |

## Tests

```bash
cd backend  && python -m pytest orchestrator/tests -q     # orchestrator, stand-in retriever
cd pipeline && python -m pytest tests -q                  # retrieval agent, stand-in LLM
cd docproc  && python -m pytest mithaq_docproc/tests -q   # extraction and OCR
```

These tests make no API calls. The T&C files used for evaluation stay out of the repo (`docproc/testset/`, git-ignored).

## Limitations and next steps

- **Compliance Verification Agent** (next phase): decide compliant / violation / needs review for each clause. It also
  needs a checklist of mandatory requirements (Annex 11, IFR articles 80–98) to detect clauses that are *missing*
  from the T&C, which clause-by-clause retrieval cannot find.
- Some PDF fonts produce wrong Arabic letters (e.g. `ق` stored as `ة`); docproc repairs most of them, not all.
- Segmentation sometimes merges the front matter or the last sections into one clause.
- LLM results can vary by a clause or two between runs.
