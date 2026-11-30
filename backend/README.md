# Document Processing Agent

The first agent in MITHAQ. It takes the T&C file the compliance officer uploaded and returns the document's
**clauses**, each with its text, its title path and its page numbers, ready for the Regulatory Retrieval Agent.

```
PDF / Word ─► 1. Extraction ─► lines with page numbers ─► 2. Segmentation ─► clauses
               (docproc/)                                   rules + LLM check
                                                            (backend/)
```

## Step 1: Extraction

Reads the file and returns clean Arabic text with page numbers: headings, list items, paragraphs and tables.
Text pages are read directly. Scanned pages go through OCR (Surya, with Tesseract as a fallback). Pages whose
numbers could not be verified are flagged for human review.

Runs locally and costs nothing. Details, setup and measured accuracy are in
[docproc/mithaq_docproc/README.md](../docproc/mithaq_docproc/README.md) (Arabic).

## Step 2: Segmentation

Splits the extracted lines into the T&C's main clauses, in the document's order.

**Rules** ([segmentation.py](segmentation.py)) find how this document numbers its main clauses (`1)`, `-8`,
`(أ)` …), skip the table of contents, and group the lines under each clause. Long clauses are cut into parts of at
most 300 words at paragraph boundaries; each part keeps its title path, e.g. `[الشروط والأحكام › 8- الاشتراك (الجزء 1 من 2)]`.

**The LLM agent** ([segmentation_agent.py](segmentation_agent.py)) then checks the rule-based split. It is given a goal
and a set of tools ([segmentation_tools.py](segmentation_tools.py)) and decides by itself which to use:

| Tool | What it does |
|---|---|
| `segment_document` | Run the rule-based split and show the outline |
| `check_segmentation` | List the problems: missing or repeated clause numbers, suspicious titles, oversized clauses |
| `view_lines`, `search_lines` | Look at the document lines |
| `get_table_of_contents` | Compare the clauses found with the document's own table of contents |
| `set_clause_start`, `split_line`, `remove_clause_start` | Fix where a clause starts (e.g. a title the OCR glued to the previous line) |
| `finish` | End with a status and a short Arabic summary |

It never writes clause text itself: it only moves clause boundaries, and every change is logged with a reason.
The result has a status: **ok** (no problems), **fixed** (problems fixed), or **needs_review** (a problem it could
not fix, such as unreadable OCR). Changed clauses are marked `fixed_by_agent` with the reason.

**Without the LLM** (no key, no credit, API error), the rule-based split is used as is, and the review continues.

## Running

The agent runs as part of the pipeline (interface or `orchestrator.run`), with the LLM by default:

```bash
cd backend
python -m orchestrator.run terms.pdf               # with the LLM check (default)
python -m orchestrator.run terms.pdf --no-llm      # rules + problem check only, no API call
python -m orchestrator.run terms.pdf --seg-rules   # rules only
```

Settings in the `.env` at the repo root: `OPENAI_API_KEY`, and optionally `SEGMENTATION_MODEL` (default `gpt-5`)
and `OPENAI_BASE_URL` for another OpenAI-compatible server.

On the three test files (22–35 pages) the whole agent takes about 11 seconds per file: 2.5 s extraction and
8.7 s segmentation with the LLM check.

## Files

| File | Contents |
|---|---|
| [`segmentation.py`](segmentation.py) | Rule-based segmentation (`segment_clauses`) |
| [`segmentation_agent.py`](segmentation_agent.py) | The LLM agent loop (`run_segmentation_agent`) |
| [`segmentation_tools.py`](segmentation_tools.py) | The agent's tools and the problem check |
| [`orchestrator/`](orchestrator/) | LangGraph pipeline that runs this agent and the Regulatory Retrieval Agent |
