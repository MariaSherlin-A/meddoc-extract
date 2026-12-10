"""Retrieval over a drug reference with LangChain + FAISS.

Used two ways:
  1. normalise_drug(): OCR often garbles drug names ("Amoxici11in"). We retrieve the
     closest reference entry and snap to it when the match is close enough.
  2. context_for(): the retrieved entries are given to the LLM extractor as grounding
     (retrieval-augmented generation).
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from rapidfuzz import fuzz

from common import DATA, ROOT

INDEX_DIR = ROOT / "models" / "drug_faiss"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _docs():
    df = pd.read_csv(DATA / "drug_reference.csv")
    for r in df.itertuples():
        text = (f"{r.drug}. Class: {r.drug_class}. Strengths: {r.common_strengths.replace(';', ', ')}. "
                f"Forms: {r.forms.replace(';', ', ')}. Used for: {r.typical_use}.")
        yield Document(page_content=text, metadata={"drug": r.drug, "strengths": r.common_strengths.split(";")})


@lru_cache(maxsize=1)
def store() -> FAISS:
    emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    if INDEX_DIR.exists():
        return FAISS.load_local(str(INDEX_DIR), emb, allow_dangerous_deserialization=True)  # our own index
    vs = FAISS.from_documents(list(_docs()), emb)
    vs.save_local(str(INDEX_DIR))
    return vs


@lru_cache(maxsize=1)
def _names():
    return [d.metadata["drug"] for d in _docs()]


def normalise_drug(raw: str, min_score: int = 70) -> tuple[str, float]:
    """Return (canonical name, score). Lexical match first (best for OCR typos),
    then vector retrieval as a fallback for word-order or partial matches."""
    if not raw:
        return raw, 0.0
    best = max(_names(), key=lambda n: fuzz.ratio(n.lower(), raw.lower()))
    score = fuzz.ratio(best.lower(), raw.lower())
    if score >= min_score:
        return best, score
    hit = store().similarity_search(raw, k=1)[0].metadata["drug"]
    s2 = fuzz.partial_ratio(hit.lower(), raw.lower())
    return (hit, s2) if s2 >= min_score else (raw, score)


def strength_is_known(drug: str, strength: str) -> bool:
    for d in _docs():
        if d.metadata["drug"] == drug:
            return strength.replace(" ", "").lower() in [s.replace(" ", "").lower() for s in d.metadata["strengths"]]
    return False


def context_for(text: str, k: int = 3) -> str:
    return "\n".join(d.page_content for d in store().similarity_search(text, k=k))
