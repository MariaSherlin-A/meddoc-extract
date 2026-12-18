"""FastAPI service for the agentic pipeline, with simple in-process monitoring.

    uvicorn api:app --app-dir src --port 8000
    POST /extract   (multipart image)  -> structured JSON + route (accept / human_review)
    GET  /health                        -> liveness and model files present
    GET  /metrics                       -> request count, review rate, LLM calls, guardrail blocks, latency p50/p95
"""
from __future__ import annotations

import statistics
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from common import ROOT

app = FastAPI(title="MedDoc Extract", version="2.0")
METRICS = {"requests": 0, "human_review": 0, "llm_calls": 0, "llm_fixed": 0, "llm_rejected": 0, "latency": []}


@lru_cache(maxsize=1)
def agent():
    from agent import build
    return build()


def ocr_image(path: str) -> dict:
    from ocr import ocr
    return ocr(path, "tesseract")


@app.get("/health")
def health():
    files = {"ner_model": (ROOT / "models" / "ner").exists(), "risk_model": (ROOT / "models" / "risk_model.pkl").exists()}
    return {"status": "ok" if all(files.values()) else "degraded", **files}


@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(415, "upload a scanned image (PNG or JPEG)")
    from agent import run
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / (Path(file.filename or "doc.png").name or "doc.png")
        p.write_bytes(await file.read())
        out = run(agent(), ocr_image(str(p)))
    METRICS["requests"] += 1
    METRICS["human_review"] += out["route"] == "human_review"
    METRICS["llm_calls"] += out["llm_called"]
    METRICS["llm_fixed"] += len(out["llm_fixed"])
    METRICS["llm_rejected"] += len(out["llm_rejected"])
    METRICS["latency"].append(time.perf_counter() - t0)
    return out


@app.get("/metrics")
def metrics():
    lat = sorted(METRICS["latency"])
    n = METRICS["requests"]
    return {"requests": n, "human_review_rate": round(METRICS["human_review"] / n, 3) if n else 0.0,
            "llm_calls": METRICS["llm_calls"], "llm_fields_fixed": METRICS["llm_fixed"],
            "llm_values_blocked": METRICS["llm_rejected"],
            "latency_p50_s": round(statistics.median(lat), 3) if lat else None,
            "latency_p95_s": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 3) if lat else None}
