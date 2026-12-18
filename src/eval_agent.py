"""Evaluate the LangGraph agent on the 60 held-out test documents (240-299).

* Risk scores are out-of-fold: each test document is scored by a risk model that never saw it
  (5-fold CV over documents 210-299), so the routing numbers are not inflated.
* The LLM runs live, only on documents the agent sends to llm_fallback; answers are cached in
  reports/agent_llm_cache.json so a rerun is fast.
* Also checks the hallucination detector on all 60 zero-shot LLM outputs from evaluate.py --llm.

usage: python src/eval_agent.py   -> reports/agent_results.json
"""
from __future__ import annotations

import json
import statistics
import time

import numpy as np

import risk_model
from agent import build, run
from common import DATA, MED, ROOT, SINGLE, evaluate, gold_pairs, load_labels, norm, pred_pairs
from grounding import is_grounded

CACHE = ROOT / "reports" / "agent_llm_cache.json"
LLM_SECONDS_PER_PAGE = 35  # measured in the earlier full LLM run (reports/llm_eval.log)


def oof_risk(ids_all, test_ids):
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold
    X, y = risk_model.build_dataset(ids_all)
    model = risk_model.load()
    probs = np.zeros(len(y))
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=7).split(X, y):
        probs[te] = clone(model).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    by_vec = {tuple(np.round(X[i], 6)): probs[i] for i in range(len(y))}
    return lambda f: float(by_vec[tuple(np.round(risk_model.vector(f), 6))])


def hallucination_check(gold, ocr, ids):
    p = ROOT / "reports" / "llm_preds.json"
    if not p.exists():
        return None
    tp = fp = fn = n = 0
    for i, pr in zip(ids, json.loads(p.read_text())):
        G, t = gold_pairs(gold[i]["fields"]), ocr[i]["text"]
        vals = [(k, pr[k]) for k in SINGLE if pr.get(k)]
        vals += [(f"med.{k}", m[k]) for m in pr.get("medications", []) for k in MED if m.get(k)]
        for f, v in vals:
            n += 1
            wrong = (f, norm(f.split(".")[-1], str(v))) not in G
            flag = not is_grounded(str(v), t)
            tp += wrong and flag; fp += (not wrong) and flag; fn += wrong and not flag
    return {"llm_values": n, "wrong_values": tp + fn, "flagged_ungrounded": tp + fp, "flagged_and_wrong": tp,
            "precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3)}


def main():
    gold = {d["id"]: d for d in load_labels()}
    ocr = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "ocr_tesseract.jsonl", encoding="utf-8")}
    test = [f"doc_{i:04d}" for i in range(240, 300)]

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    llm_seconds = []

    def llm_fn(text):
        if text not in cache:
            from llm_extract import extract
            t0 = time.perf_counter()
            cache[text] = extract(text)
            llm_seconds.append(time.perf_counter() - t0)
            CACHE.write_text(json.dumps(cache))
        return cache[text]

    app = build(llm_fn=llm_fn, risk_fn=oof_risk([f"doc_{i:04d}" for i in range(210, 300)], test))
    outs = []
    for k, i in enumerate(test, 1):
        outs.append(run(app, ocr[i]))
        print(f"{k}/60 {i} {outs[-1]['route']} {outs[-1]['reason']}", flush=True)

    golds = [gold[i]["fields"] for i in test]
    wrong = [gold_pairs(g) != pred_pairs(o) for g, o in zip(golds, outs)]
    review = [o["route"] == "human_review" for o in outs]
    acc = [not r for r in review]
    node_times = {}
    for o in outs:
        for n, t in o["timings"].items():
            node_times.setdefault(n, []).append(t)
    pct = lambda v, q: sorted(v)[min(len(v) - 1, int(q * len(v)))]
    llm_calls = sum(o["llm_called"] for o in outs)
    report = {
        "test_docs": len(test),
        "extraction": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in evaluate(golds, outs).items()
                       if k != "per_field_f1"},
        "routing": {
            "docs_with_any_error": sum(wrong),
            "sent_to_human_review": sum(review),
            "error_docs_caught": sum(w and r for w, r in zip(wrong, review)),
            "clean_docs_sent_to_review": sum(r and not w for w, r in zip(wrong, review)),
            "straight_through_rate": round(sum(acc) / len(acc), 3),
            "straight_through_doc_accuracy": round(sum(a and not w for a, w in zip(acc, wrong)) / max(sum(acc), 1), 3),
            "reasons": {r: sum(o["route"] == "human_review" and o["reason"].startswith(r) for o in outs)
                        for r in ("rule flags", "ungrounded", "risk")},
        },
        "llm_fallback": {
            "llm_calls": llm_calls, "llm_calls_if_llm_on_every_doc": len(test),
            "fields_fixed": sum(len(o["llm_fixed"]) for o in outs),
            "llm_values_rejected_by_guardrails": sum(len(o["llm_rejected"]) for o in outs),
            "measured_llm_seconds_per_call": round(statistics.mean(llm_seconds), 1) if llm_seconds else "cached",
        },
        "latency_seconds": {n: {"mean": round(statistics.mean(v), 3), "p95": round(pct(v, 0.95), 3), "calls": len(v)}
                            for n, v in node_times.items()},
        "hallucination_detector_on_zero_shot_llm": hallucination_check(gold, ocr, test),
    }
    (ROOT / "reports" / "agent_results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
