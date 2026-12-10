"""OCR every document once and cache the result (OCR is the slow step).

usage: python src/run_ocr.py tesseract        # all documents
       python src/run_ocr.py easyocr 240 300  # a slice, e.g. the test split
"""
import json
import sys
import time

from common import DATA, load_labels
from ocr import ocr

engine = sys.argv[1] if len(sys.argv) > 1 else "tesseract"
lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, None)
docs = load_labels()[lo:hi]
out = DATA / f"ocr_{engine}.jsonl"
t0 = time.time()
with open(out, "w", encoding="utf-8") as fh:
    for i, d in enumerate(docs, 1):
        r = ocr(str(DATA / "docs" / f"{d['id']}.png"), engine)
        fh.write(json.dumps({"id": d["id"], **r}) + "\n")
        if i % 25 == 0:
            print(f"{i}/{len(docs)}  {time.time() - t0:.0f}s", flush=True)
print(f"done: {len(docs)} docs -> {out} in {time.time() - t0:.0f}s")
