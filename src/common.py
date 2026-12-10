"""Shared schema, normalisation, BIO auto-labelling and field-level evaluation."""
from __future__ import annotations

import json
import re
from pathlib import Path

from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

SINGLE = {"patient_name": "PATIENT", "patient_age": "AGE", "date": "DATE", "prescriber": "PRESCRIBER",
          "mrn": "MRN", "diagnosis": "DIAGNOSIS"}
MED = {"drug": "DRUG", "strength": "STRENGTH", "frequency": "FREQ", "duration": "DURATION"}
ENTITY_TYPES = list(SINGLE.values()) + list(MED.values())
LABELS = ["O"] + [f"{p}-{e}" for e in ENTITY_TYPES for p in ("B", "I")]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}


def load_labels():
    with open(DATA / "labels.jsonl", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


def norm(field: str, v: str) -> str:
    v = (v or "").lower().strip()
    if field == "prescriber":
        v = re.sub(r"^dr\.?\s*", "", v)
    v = re.sub(r"[^a-z0-9/.\- ]", "", v)
    v = re.sub(r"\s+", "" if field in ("strength", "mrn", "date") else " ", v).strip(" .")
    return v


def gold_pairs(fields: dict) -> set:
    pairs = {(k, norm(k, fields[k])) for k in SINGLE if k in fields}
    for i, m in enumerate(fields.get("medications", [])):
        pairs |= {(f"med.{k}", norm(k, m[k])) for k in MED}
    return pairs


def pred_pairs(pred: dict) -> set:
    pairs = {(k, norm(k, pred[k])) for k in SINGLE if pred.get(k)}
    for m in pred.get("medications", []) or []:
        pairs |= {(f"med.{k}", norm(k, m.get(k, ""))) for k in MED if m.get(k)}
    return pairs


def evaluate(golds: list[dict], preds: list[dict]) -> dict:
    """Micro P/R/F1 over (field, value) pairs, plus per-field F1."""
    per = {}
    tp = fp = fn = 0
    for g, p in zip(golds, preds):
        G, P = gold_pairs(g), pred_pairs(p)
        for f, _ in G | P:
            per.setdefault(f, [0, 0, 0])
        for x in P & G: per[x[0]][0] += 1
        for x in P - G: per[x[0]][1] += 1
        for x in G - P: per[x[0]][2] += 1
        tp += len(P & G); fp += len(P - G); fn += len(G - P)
    f1 = lambda t, a, b: 2 * t / (2 * t + a + b) if t else 0.0
    return {"precision": tp / (tp + fp) if tp + fp else 0, "recall": tp / (tp + fn) if tp + fn else 0,
            "f1": f1(tp, fp, fn), "per_field_f1": {k: round(f1(*v), 3) for k, v in sorted(per.items())}}


# ---------- BIO auto-labelling: project gold values onto OCR words ----------
def _spans(fields: dict):
    for k, e in SINGLE.items():
        if fields.get(k):
            yield e, fields[k]
    for m in fields.get("medications", []):
        for k, e in MED.items():
            yield e, m[k]


def bio_tags(words: list[str], fields: dict, threshold: int = 85) -> list[str]:
    tags = ["O"] * len(words)
    low = [re.sub(r"[^a-z0-9/.\-]", "", w.lower()) for w in words]
    # longest values first so "Dr. Asha Rao" wins over a shorter overlapping span
    for ent, value in sorted(_spans(fields), key=lambda s: -len(s[1])):
        target = re.sub(r"[^a-z0-9/.\- ]", "", value.lower()).split()
        n = len(target)
        if not n:
            continue
        joined_t = " ".join(target)
        for i in range(len(words) - n + 1):
            if any(t != "O" for t in tags[i:i + n]):
                continue
            if fuzz.ratio(" ".join(low[i:i + n]), joined_t) >= threshold:
                tags[i] = f"B-{ent}"
                for j in range(i + 1, i + n):
                    tags[j] = f"I-{ent}"
    return tags


def spans_from_tags(words: list[str], tags: list[str]) -> list[tuple[str, str]]:
    out, cur, ent = [], [], None
    for w, t in zip(words, tags):
        if t.startswith("B-") or (t.startswith("I-") and ent != t[2:]):
            if cur: out.append((ent, " ".join(cur)))
            cur, ent = [w], t[2:]
        elif t.startswith("I-") and ent == t[2:]:
            cur.append(w)
        else:
            if cur: out.append((ent, " ".join(cur)))
            cur, ent = [], None
    if cur: out.append((ent, " ".join(cur)))
    return out


def assemble(spans: list[tuple[str, str]]) -> dict:
    """Turn entity spans into the output JSON. Medication fields are zipped in reading order."""
    inv = {v: k for k, v in SINGLE.items()}
    pred, meds = {}, {k: [] for k in MED}
    inv_med = {v: k for k, v in MED.items()}
    for ent, text in spans:
        if ent in inv and inv[ent] not in pred:
            pred[inv[ent]] = text
        elif ent in inv_med:
            meds[inv_med[ent]].append(text)
    n = max((len(v) for v in meds.values()), default=0)
    pred["medications"] = [{k: (meds[k][i] if i < len(meds[k]) else "") for k in MED} for i in range(n)]
    return pred
