"""LLM extraction with LangChain: prompt template + retrieved drug context -> JSON.

Runs a small open model locally (no API key, no patient data leaves the machine).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from langchain_core.prompts import ChatPromptTemplate

from rag import context_for

LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You extract structured data from OCR text of healthcare documents. The OCR may contain errors. "
     "Return ONLY a JSON object with these keys: patient_name, patient_age, date, prescriber, mrn, diagnosis, "
     "medications (a list of objects with drug, strength, frequency, duration). "
     "Copy values exactly as written in the document; use \"\" when a field is absent. "
     "Use the drug reference only to correct misspelled drug names, never to add drugs."),
    ("human", "Drug reference:\n{context}\n\nOCR text:\n{text}\n\nJSON:"),
])


@lru_cache(maxsize=1)
def chain():
    from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
    llm = HuggingFacePipeline.from_model_id(
        model_id=LLM_MODEL, task="text-generation",
        pipeline_kwargs={"max_new_tokens": 320, "do_sample": False, "return_full_text": False})
    return PROMPT | ChatHuggingFace(llm=llm)


def parse_json(s: str) -> dict:
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return {}
    try:
        out = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    out = {k: ("" if v is None else v) for k, v in out.items()}
    out["medications"] = [x for x in out.get("medications", []) if isinstance(x, dict)]
    for k, v in list(out.items()):
        if k != "medications" and not isinstance(v, str):
            out[k] = str(v)
    return out


def extract(text: str) -> dict:
    msg = chain().invoke({"text": text, "context": context_for(text)})
    return parse_json(msg.content)
