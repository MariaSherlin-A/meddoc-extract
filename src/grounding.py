"""Hallucination detection: is every extracted value actually present in the OCR text?

An extractor (NER or LLM) may return a value that the document never says: a reworded
frequency ("Three times daily" for "Thrice daily"), an invented field ("[]" as a diagnosis),
or a drug pulled from the retrieved context instead of the page. A value is *grounded* when
its normalised form appears in the OCR text, allowing small OCR differences (fuzzy match).
Ungrounded values are treated as possible hallucinations and are never auto-accepted.
"""
from __future__ import annotations

import re

from rapidfuzz import fuzz

from common import MED, SINGLE

THRESHOLD = 90  # partial-ratio needed to count a value as present despite OCR noise


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9/.\- ]", " ", (s or "").lower())).strip()


def is_grounded(value: str, text: str, threshold: int = THRESHOLD) -> bool:
    v, t = _clean(value), _clean(text)
    if not v:
        return True  # an empty value claims nothing
    if v in t:
        return True
    return len(v) >= 4 and fuzz.partial_ratio(v, t) >= threshold


def ungrounded_fields(pred: dict, text: str) -> list[str]:
    """Field paths whose values do not appear in the source text, e.g. ['diagnosis', 'med[1].frequency']."""
    out = [k for k in SINGLE if pred.get(k) and not is_grounded(str(pred[k]), text)]
    for i, m in enumerate(pred.get("medications", []) or []):
        out += [f"med[{i}].{k}" for k in MED if m.get(k) and not is_grounded(str(m[k]), text)]
    return out
