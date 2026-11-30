"""Run one T&C file through the orchestrator from the command line (output: retrieval.json)."""
import argparse
import json
import uuid

from . import paths  # noqa: F401
from .graph import SegmentationAgent, build_graph, default_segment
from .stubs import StubRetriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--stub", action="store_true", help="stand-in retriever")
    ap.add_argument("--plain", action="store_true", help="plain search instead of the Regulatory Retrieval Agent")
    ap.add_argument("--no-llm", action="store_true", help="both agents without their LLM steps (rules only, no API call)")
    ap.add_argument("--seg-rules", action="store_true", help="rule-based segmentation instead of the segmentation agent")
    ap.add_argument("--mode", default="dense", choices=["dense", "bm25", "hybrid"])
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--out", default="retrieval.json")
    a = ap.parse_args()

    if a.stub:
        retriever = StubRetriever()
    else:
        from retriever import RegulationRetriever
        retriever = RegulationRetriever()
        if not a.plain:
            from retrieval_agent import LLM, RetrievalAgent
            llm = None
            if not a.no_llm:
                try:
                    llm = LLM()
                except Exception as e:   # no key / server down: the agent works with its rule-based steps
                    print(f"LLM step off, the agent uses its rule-based steps only: {e}")
            retriever = RetrievalAgent(retriever, llm=llm)

    segment = default_segment if a.seg_rules else SegmentationAgent(use_llm=not a.no_llm)
    graph = build_graph(retriever, segment=segment, k=a.k, search_kwargs={"mode": a.mode})
    state = graph.invoke({"review_id": uuid.uuid4().hex[:8], "file_path": a.file, "results": []},
                         {"max_concurrency": 8})
    if state.get("output"):
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(state["output"], f, ensure_ascii=False, indent=1)
        print("clauses:", len(state["output"]["clauses"]), "->", a.out)
        if state["output"].get("segmentation"):
            seg = state["output"]["segmentation"]
            print("LLM segmentation:", seg["status"], "|", seg["summary"], "| changes:", len(seg["changes"]))


if __name__ == "__main__":
    main()
