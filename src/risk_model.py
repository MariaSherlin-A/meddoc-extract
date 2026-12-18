"""Review-risk model (scikit-learn): predict which documents the pipeline got wrong.

Validation rules only catch errors that break a rule (bad date, bad MRN, unknown strength).
This model looks at signals the rules ignore (OCR confidence, NER confidence, missing fields)
and scores how likely a document is to contain an error, so the agent can send risky
documents to a human even when no rule fired.

Data: documents 210-299, which the NER model never trained on. Label = the pipeline output
differs from the ground truth in any field. Model choice by 5-fold stratified cross-validation;
the chosen model is refit on all 90 documents and saved with pickle.

usage: python src/risk_model.py        -> models/risk_model.pkl + reports/risk_model.json
"""
from __future__ import annotations

import json
import pickle

import numpy as np

from common import DATA, ROOT, SINGLE, gold_pairs, load_labels, pred_pairs
from grounding import ungrounded_fields

MODEL_PATH = ROOT / "models" / "risk_model.pkl"
FEATURES = ["ocr_mean_conf", "ocr_min_word_conf", "low_conf_words", "ner_min_conf", "ner_mean_conf",
            "n_flags", "n_meds", "missing_fields", "unverified_strengths", "ungrounded_values", "n_words"]


def features(ocr: dict, pred: dict, ner_stats: dict, flags: list[str]) -> dict:
    confs = [w["conf"] for ln in ocr["lines"] for w in ln]
    meds = pred.get("medications", []) or []
    return {
        "ocr_mean_conf": ocr["mean_conf"],
        "ocr_min_word_conf": min(confs, default=0.0),
        "low_conf_words": sum(c < 0.6 for c in confs),
        "ner_min_conf": ner_stats["ner_min_conf"],
        "ner_mean_conf": ner_stats["ner_mean_conf"],
        "n_flags": len(flags),
        "n_meds": len(meds),
        "missing_fields": sum(not pred.get(k) for k in SINGLE),
        "unverified_strengths": sum(bool(m.get("drug")) and not m.get("strength_verified") for m in meds),
        "ungrounded_values": len(ungrounded_fields(pred, ocr["text"])),
        "n_words": len(confs),
    }


def vector(f: dict) -> list[float]:
    return [float(f[k]) for k in FEATURES]


def load():
    with open(MODEL_PATH, "rb") as fh:  # our own model file, written by main() below
        return pickle.load(fh)


def score(model, f: dict) -> float:
    return float(model.predict_proba(np.array([vector(f)]))[0, 1])


def build_dataset(ids):
    from pipeline import ner_extract_with_conf, validate, with_rag
    gold = {d["id"]: d for d in load_labels()}
    ocr = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "ocr_tesseract.jsonl", encoding="utf-8")}
    X, y = [], []
    for i in ids:
        o = ocr[i]
        words = [w["text"] for ln in o["lines"] for w in ln]
        pred, stats = ner_extract_with_conf(words)
        pred = with_rag(pred)
        X.append(vector(features(o, pred, stats, validate(pred))))
        y.append(int(gold_pairs(gold[i]["fields"]) != pred_pairs(pred)))
    return np.array(X), np.array(y)


def main():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ids = [f"doc_{i:04d}" for i in range(210, 300)]
    X, y = build_dataset(ids)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    candidates = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=7),
    }
    report = {"docs": len(y), "error_docs": int(y.sum()), "features": FEATURES, "cv": {}}
    for name, m in candidates.items():
        p = cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1]
        hi = p >= 0.5
        report["cv"][name] = {"roc_auc": round(roc_auc_score(y, p), 3), "avg_precision": round(average_precision_score(y, p), 3),
                              "recall_at_0.5": round(float((hi & (y == 1)).sum() / max(y.sum(), 1)), 3),
                              "precision_at_0.5": round(float((hi & (y == 1)).sum() / max(hi.sum(), 1)), 3)}
    best = max(report["cv"], key=lambda k: report["cv"][k]["roc_auc"])
    report["chosen"] = best
    model = candidates[best].fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    with open(MODEL_PATH, "wb") as fh:
        pickle.dump(model, fh)
    (ROOT / "reports" / "risk_model.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
