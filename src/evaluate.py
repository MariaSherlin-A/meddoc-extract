"""Compare extraction methods on the held-out test split (docs 240-299).

usage: python src/evaluate.py            # rules, NER, NER+RAG, OCR engines
       python src/evaluate.py --llm      # also the LangChain LLM extractor (slow on CPU)
"""
import json
import sys
import time

from rapidfuzz.distance import Levenshtein

import rules
from common import DATA, ROOT, evaluate, load_labels
from pipeline import ner_extract, with_rag

TEST = range(240, 300)


def load_ocr(engine):
    p = DATA / f"ocr_{engine}.jsonl"
    return {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")} if p.exists() else {}


def cer(ref, hyp):
    return Levenshtein.distance(ref, hyp) / max(len(ref), 1)


def main():
    gold = {d["id"]: d for d in load_labels()}
    ids = [f"doc_{i:04d}" for i in TEST]
    golds = [gold[i]["fields"] for i in ids]
    report = {"test_docs": len(ids)}

    # OCR quality: character error rate vs the text that was rendered
    for engine in ("tesseract", "easyocr"):
        o = load_ocr(engine)
        have = [i for i in ids if i in o]
        if have:
            clean = lambda s: " ".join(s.split())
            report[f"ocr_cer_{engine}"] = round(sum(cer(clean(gold[i]["text"]), clean(o[i]["text"])) for i in have) / len(have), 4)

    o = load_ocr("tesseract")
    texts = [o[i]["text"] for i in ids]
    words = [[w["text"] for ln in o[i]["lines"] for w in ln] for i in ids]
    methods = {"rules (regex)": [rules.extract(t) for t in texts]}
    ner = [ner_extract(w) for w in words]
    methods["NER (DistilBERT)"] = ner
    methods["NER + RAG drug normalisation"] = [with_rag(p) for p in ner]
    if "--llm" in sys.argv:
        from llm_extract import extract
        t0, preds = time.time(), []
        for k, t in enumerate(texts, 1):
            preds.append(extract(t))
            print(f"llm {k}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
        methods["LLM + RAG (LangChain, Qwen2.5-1.5B)"] = preds
        (ROOT / "reports" / "llm_preds.json").write_text(json.dumps(preds, indent=1))

    report["methods"] = {m: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in evaluate(golds, p).items()}
                         for m, p in methods.items()}
    # human-in-the-loop routing: validation flags send a document to review
    from common import gold_pairs, pred_pairs
    from pipeline import validate
    rag = methods["NER + RAG drug normalisation"]
    wrong = [gold_pairs(g) != pred_pairs(p) for g, p in zip(golds, rag)]
    flagged = [bool(validate(p)) for p in rag]
    auto = [not f for f in flagged]
    report["review_routing"] = {
        "docs_with_any_error": sum(wrong),
        "docs_flagged_for_review": sum(flagged),
        "error_docs_caught_by_flags": sum(w and f for w, f in zip(wrong, flagged)),
        "straight_through_rate": round(sum(auto) / len(auto), 3),
        "straight_through_doc_accuracy": round(sum(a and not w for a, w in zip(auto, wrong)) / max(sum(auto), 1), 3),
        "doc_accuracy_without_review": round(1 - sum(wrong) / len(wrong), 3),
    }
    print(report["review_routing"])

    out = ROOT / "reports" / ("results_llm.json" if "--llm" in sys.argv else "results.json")
    out.write_text(json.dumps(report, indent=2))
    for m, r in report["methods"].items():
        print(f"{m:42s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}")
    print({k: v for k, v in report.items() if k.startswith("ocr")})


if __name__ == "__main__":
    main()
