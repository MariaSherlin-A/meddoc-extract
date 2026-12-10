"""Streamlit demo: upload a scanned prescription or clinical form, get structured JSON."""
import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from ocr import ocr  # noqa: E402
from pipeline import ner_extract, validate, with_rag  # noqa: E402

st.set_page_config(page_title="MedDoc Extract", layout="wide")
st.title("MedDoc Extract")
st.caption("Scanned prescription or clinical form → OCR → transformer NER → drug-reference RAG → JSON. Synthetic data only.")

samples = sorted((Path(__file__).parent / "data" / "docs").glob("doc_02[4-9]*.png"))[:20]
up = st.file_uploader("Upload a document image", type=["png", "jpg", "jpeg"])
pick = st.selectbox("…or pick a held-out test document", [p.name for p in samples]) if samples else None
engine = st.radio("OCR engine", ["tesseract", "easyocr"], horizontal=True)

path = None
if up:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix)
    tmp.write(up.getvalue()); tmp.close(); path = tmp.name
elif pick:
    path = str(Path(__file__).parent / "data" / "docs" / pick)

if path:
    left, right = st.columns(2)
    left.image(path, width="stretch")
    with st.spinner("Reading the document…"):
        o = ocr(path, engine)
        words = [w["text"] for ln in o["lines"] for w in ln]
        result = with_rag(ner_extract(words))
    right.metric("Mean OCR confidence", f"{o['mean_conf']:.0%}")
    right.subheader("Extracted fields")
    right.json(result)
    flags = validate(result)
    if flags:
        right.warning("Needs human review: " + ", ".join(flags))
    else:
        right.success("All validation checks passed: straight-through processing.")
    with right.expander("OCR text"):
        st.text(o["text"])
