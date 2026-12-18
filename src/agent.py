"""Agentic extraction workflow with LangGraph.

    ner -> rag -> check -> risk --(clean & low risk)--------------------------> accept
                                 \--(rule flags)--> llm_fallback -> recheck --> accept | human_review
                                 \--(no flags, high risk)-------------------------> human_review

* The fast fine-tuned NER model handles every document (< 1 s/page on CPU).
* The slow LLM (~35 s/page on CPU) is called ONLY for documents with rule flags, and only the
  flagged fields may be replaced -- this keeps latency and compute cost low.
* Every value the LLM proposes must pass the grounding check (hallucination detection) and the
  same validation rules (guardrails) before it can be used.
* The scikit-learn risk model sends documents to a human when no rule fired but the signals look bad.
* Each node records its latency, so the run can be monitored.
"""
from __future__ import annotations

import re
import time
from typing import Any, Callable, TypedDict

from langgraph.graph import END, StateGraph

from grounding import is_grounded, ungrounded_fields
from pipeline import ner_extract_with_conf, validate, with_rag

RISK_THRESHOLD = 0.5


class State(TypedDict, total=False):
    ocr: dict
    pred: dict
    ner_stats: dict
    flags: list[str]
    ungrounded: list[str]
    risk: float
    llm_called: bool
    llm_fixed: list[str]
    llm_rejected: list[str]
    route: str
    reason: str
    timings: dict


def _timed(name: str, fn: Callable[[State], dict]) -> Callable[[State], dict]:
    def node(state: State) -> dict:
        t0 = time.perf_counter()
        out = fn(state)
        out["timings"] = {**state.get("timings", {}), name: round(time.perf_counter() - t0, 4)}
        return out
    return node


def _get(pred: dict, path: str):
    m = re.fullmatch(r"med\[(\d+)\]\.(\w+)", path)
    if m:
        meds = pred.get("medications", [])
        i = int(m.group(1))
        return meds[i].get(m.group(2), "") if i < len(meds) else ""
    return pred.get(path, "")


def _set(pred: dict, path: str, value) -> None:
    m = re.fullmatch(r"med\[(\d+)\]\.(\w+)", path)
    if m:
        pred["medications"][int(m.group(1))][m.group(2)] = value
    else:
        pred[path] = value


def build(llm_fn: Callable[[str], dict] | None = None, risk_fn: Callable[[dict], float] | None = None):
    """Compile the graph. llm_fn(text)->dict and risk_fn(features)->prob can be swapped for tests/evaluation."""
    if llm_fn is None:
        from llm_extract import extract as llm_fn
    if risk_fn is None:
        import risk_model
        _m = risk_model.load()
        risk_fn = lambda f: risk_model.score(_m, f)

    def ner(s: State) -> dict:
        words = [w["text"] for ln in s["ocr"]["lines"] for w in ln]
        pred, stats = ner_extract_with_conf(words)
        return {"pred": pred, "ner_stats": stats}

    def rag(s: State) -> dict:
        return {"pred": with_rag(s["pred"])}

    def check(s: State) -> dict:
        return {"flags": validate(s["pred"]), "ungrounded": ungrounded_fields(s["pred"], s["ocr"]["text"])}

    def risk(s: State) -> dict:
        from risk_model import features
        return {"risk": risk_fn(features(s["ocr"], s["pred"], s["ner_stats"], s["flags"]))}

    def llm_fallback(s: State) -> dict:
        """Ask the LLM again, but accept its value for a flagged field only if it is grounded in the page."""
        text = s["ocr"]["text"]
        llm = llm_fn(text)
        pred = {**s["pred"], "medications": [dict(m) for m in s["pred"].get("medications", [])]}
        fixed, rejected = [], []
        for path in s["flags"]:
            try:
                new = _get(llm, path)
            except (KeyError, IndexError, TypeError):
                new = ""
            if not new or str(new) == str(_get(pred, path)):
                continue
            if not is_grounded(str(new), text):
                rejected.append(path)  # hallucination blocked
                continue
            trial = {**pred, "medications": [dict(m) for m in pred.get("medications", [])]}
            _set(trial, path, str(new))
            trial = with_rag(trial) if path.startswith("med[") else trial
            if path not in validate(trial):  # guardrail: the replacement must pass the rule it failed
                pred, fixed = trial, fixed + [path]
            else:
                rejected.append(path)
        return {"pred": pred, "llm_called": True, "llm_fixed": fixed, "llm_rejected": rejected}

    def recheck(s: State) -> dict:
        return {"flags": validate(s["pred"]), "ungrounded": ungrounded_fields(s["pred"], s["ocr"]["text"])}

    def accept(s: State) -> dict:
        return {"route": "accept", "reason": "all rules pass, values grounded, low risk"}

    def human_review(s: State) -> dict:
        why = (f"rule flags {s['flags']}" if s.get("flags") else
               f"ungrounded values {s['ungrounded']}" if s.get("ungrounded") else f"risk {s.get('risk', 0):.2f}")
        return {"route": "human_review", "reason": why}

    def after_risk(s: State) -> str:
        if s["flags"]:
            return "llm_fallback"
        if s["ungrounded"] or s["risk"] >= RISK_THRESHOLD:
            return "human_review"
        return "accept"

    def after_recheck(s: State) -> str:
        return "human_review" if s["flags"] or s["ungrounded"] else "accept"

    g = StateGraph(State)
    for name, fn in [("ner", ner), ("rag", rag), ("check", check), ("risk", risk), ("llm_fallback", llm_fallback),
                     ("recheck", recheck), ("accept", accept), ("human_review", human_review)]:
        g.add_node(name, _timed(name, fn))
    g.set_entry_point("ner")
    g.add_edge("ner", "rag")
    g.add_edge("rag", "check")
    g.add_edge("check", "risk")
    g.add_conditional_edges("risk", after_risk, ["llm_fallback", "human_review", "accept"])
    g.add_edge("llm_fallback", "recheck")
    g.add_conditional_edges("recheck", after_recheck, ["human_review", "accept"])
    g.add_edge("accept", END)
    g.add_edge("human_review", END)
    return g.compile()


def run(app, ocr: dict) -> dict[str, Any]:
    s = app.invoke({"ocr": ocr, "timings": {}})
    return {"route": s["route"], "reason": s["reason"], "risk": round(s.get("risk", 0.0), 3),
            "review_flags": s.get("flags", []), "ungrounded": s.get("ungrounded", []),
            "llm_called": s.get("llm_called", False), "llm_fixed": s.get("llm_fixed", []),
            "llm_rejected": s.get("llm_rejected", []), "timings": s["timings"],
            "ocr_confidence": round(ocr["mean_conf"], 3), **s["pred"]}


if __name__ == "__main__":
    import json
    import sys

    from ocr import ocr as run_ocr
    print(json.dumps(run(build(), run_ocr(sys.argv[1], "tesseract")), indent=2))
