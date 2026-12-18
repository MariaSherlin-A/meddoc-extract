"""Fast tests: grounding check, agent routing with a stub LLM, and the API with a stub agent.

run: python -m pytest tests -q
"""
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from grounding import is_grounded, ungrounded_fields  # noqa: E402

TEXT = "Patient: Elijah Wason Age: 21 yrs\nDate: 2025-02-20\n1. Tab. Ondansetron 4 mg\nThrice daily x 5 days"


def test_grounded_values_pass():
    assert is_grounded("Elijah Wason", TEXT)
    assert is_grounded("4 mg", TEXT)
    assert is_grounded("", TEXT)


def test_invented_values_are_flagged():
    assert not is_grounded("Three times daily", TEXT)   # reworded by an LLM
    assert not is_grounded("Amoxicillin", TEXT)          # not on the page
    pred = {"patient_name": "Elijah Wason", "diagnosis": "Migraine",
            "medications": [{"drug": "Ondansetron", "strength": "8 mg", "frequency": "Thrice daily", "duration": "5 days"}]}
    assert ungrounded_fields(pred, TEXT) == ["diagnosis", "med[0].strength"]


def _ocr(doc_id):
    for line in open(ROOT / "data" / "ocr_tesseract.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d["id"] == doc_id:
            return d


def test_agent_routes_and_times_every_node():
    from agent import build, run
    calls = []
    app = build(llm_fn=lambda t: calls.append(t) or {}, risk_fn=lambda f: 0.0)
    out = run(app, _ocr("doc_0241"))
    assert out["route"] in {"accept", "human_review"}
    assert {"ner", "rag", "check", "risk"} <= set(out["timings"])
    assert out["llm_called"] == bool(calls)  # LLM only when a rule flag fired


def test_high_risk_goes_to_review():
    from agent import build, run
    out = run(build(llm_fn=lambda t: {}, risk_fn=lambda f: 0.99), _ocr("doc_0241"))
    assert out["route"] == "human_review"


def test_api_health_extract_metrics(monkeypatch):
    from fastapi.testclient import TestClient
    import api
    fake = {"route": "accept", "reason": "stub", "risk": 0.1, "review_flags": [], "ungrounded": [], "llm_called": False,
            "llm_fixed": [], "llm_rejected": [], "timings": {}, "ocr_confidence": 0.9, "medications": []}
    monkeypatch.setattr(api, "ocr_image", lambda p: {})
    monkeypatch.setattr(api, "agent", lambda: None)
    monkeypatch.setattr("agent.run", lambda app, o: fake)
    c = TestClient(api.app)
    assert c.get("/health").status_code == 200
    r = c.post("/extract", files={"file": ("doc.png", io.BytesIO(b"x"), "image/png")})
    assert r.status_code == 200 and r.json()["route"] == "accept"
    assert c.post("/extract", files={"file": ("a.txt", io.BytesIO(b"x"), "text/plain")}).status_code == 415
    m = c.get("/metrics").json()
    assert m["requests"] == 1 and m["human_review_rate"] == 0.0
