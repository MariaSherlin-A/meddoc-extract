"""End-to-end: image -> OCR -> transformer NER -> RAG normalisation -> JSON."""
from __future__ import annotations

import json
import sys
from functools import lru_cache

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from common import ROOT, assemble, spans_from_tags

NER_DIR = ROOT / "models" / "ner"


@lru_cache(maxsize=1)
def _ner():
    tok = AutoTokenizer.from_pretrained(str(NER_DIR))
    model = AutoModelForTokenClassification.from_pretrained(str(NER_DIR)).eval()
    return tok, model


def ner_tags(words: list[str]) -> list[str]:
    tok, model = _ner()
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        ids = model(**enc).logits.argmax(-1)[0].tolist()
    tags, seen = ["O"] * len(words), set()
    for pos, wid in enumerate(enc.word_ids(0)):
        if wid is not None and wid not in seen:
            tags[wid] = model.config.id2label[ids[pos]]; seen.add(wid)
    return tags


def ner_extract(words: list[str]) -> dict:
    return assemble(spans_from_tags(words, ner_tags(words)))


def ner_extract_with_conf(words: list[str]) -> tuple[dict, dict]:
    """Like ner_extract, plus the model's softmax confidence on the tokens it tagged as entities."""
    tok, model = _ner()
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        probs = model(**enc).logits.softmax(-1)[0]
    best, ids = probs.max(-1)
    tags, conf, seen = ["O"] * len(words), [], set()
    for pos, wid in enumerate(enc.word_ids(0)):
        if wid is not None and wid not in seen:
            seen.add(wid)
            tags[wid] = model.config.id2label[ids[pos].item()]
            if tags[wid] != "O":
                conf.append(best[pos].item())
    stats = {"ner_min_conf": min(conf, default=0.0), "ner_mean_conf": sum(conf) / len(conf) if conf else 0.0}
    return assemble(spans_from_tags(words, tags)), stats


def with_rag(pred: dict) -> dict:
    """Snap OCR-garbled drug names to the reference and flag unusual strengths."""
    from rag import normalise_drug, strength_is_known
    out = json.loads(json.dumps(pred))
    for m in out.get("medications", []):
        m["drug"], score = normalise_drug(m.get("drug", ""))
        m["strength_verified"] = strength_is_known(m["drug"], m.get("strength", ""))
    return out


def validate(pred: dict) -> list[str]:
    """Business rules that catch OCR digit errors. Flagged fields go to a human reviewer."""
    import re
    from datetime import date, datetime
    flags = []
    d = pred.get("date", "")
    if d:
        for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(d.strip(), fmt).date()
                if not date(2015, 1, 1) <= dt <= date.today():
                    flags.append("date")
                break
            except ValueError:
                continue
        else:
            flags.append("date")
    if pred.get("mrn") and not re.fullmatch(r"MRN\d{6}", pred["mrn"].strip()):
        flags.append("mrn")
    age = pred.get("patient_age", "")
    if age and not (age.isdigit() and 0 < int(age) < 110):
        flags.append("patient_age")
    if pred.get("patient_name") and len(pred["patient_name"].split()) < 2:
        flags.append("patient_name")
    for i, m in enumerate(pred.get("medications", [])):
        if m.get("drug") and not m.get("strength_verified"):
            flags.append(f"med[{i}].strength")
        if m.get("frequency") and not re.fullmatch(r"\d-\d-\d|Once daily|Twice daily|Thrice daily|At bedtime|BD|TDS|OD|SOS",
                                                   m["frequency"].strip()):
            flags.append(f"med[{i}].frequency")
    return flags


def run(image_path: str, engine: str = "tesseract") -> dict:
    from ocr import ocr
    o = ocr(image_path, engine)
    words = [w["text"] for ln in o["lines"] for w in ln]
    pred = with_rag(ner_extract(words))
    flags = validate(pred)
    return {"ocr_confidence": round(o["mean_conf"], 3), "needs_review": bool(flags), "review_flags": flags, **pred}


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), indent=2))
