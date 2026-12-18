# MedDoc Extract

**Structured data extraction from scanned healthcare documents: OCR → transformer NER → RAG → validated JSON.**

Health plans and TPAs receive thousands of faxed and scanned prescriptions, referral forms and prior-authorization requests every day. Someone has to key the patient, prescriber, drug and dosage into a system. This project automates that step and, just as importantly, knows when *not* to trust itself and sends a document to a human reviewer.

```
scanned image ──► OpenCV cleanup ──► OCR (Tesseract / EasyOCR) ──► DistilBERT token classifier
                                                                         │
             JSON + review flags ◄── validation rules ◄── FAISS drug-reference lookup (LangChain)
```

![sample](samples/doc_0268.png)

## Results (60 held-out test documents)

| Method | Precision | Recall | F1 |
|---|---|---|---|
| Regex rules (baseline) | 0.920 | 0.860 | 0.889 |
| **Fine-tuned DistilBERT NER** | **0.961** | **0.955** | **0.958** |
| DistilBERT NER + RAG drug normalisation | 0.961 | 0.955 | 0.958 |
| LLM + RAG (LangChain, Qwen2.5-1.5B-Instruct, zero-shot) | 0.728 | 0.717 | 0.722 |

Field-level micro-averaged scores: a field counts as correct only if its normalised value matches exactly.

**Human-in-the-loop routing** (validation rules on the NER + RAG output):

| | |
|---|---|
| Documents fully correct with no review | 70.0% (42/60) |
| Documents flagged for review | 13 — every one of them really had an error |
| Errors caught by the flags | 13 of 18 error documents |
| Straight-through (auto-accepted) documents fully correct | 89.4% |

**OCR character error rate** after preprocessing: Tesseract 7.4%, EasyOCR 9.7% (and several times slower on CPU), so Tesseract is the default.

### What the numbers taught me

- **Regex breaks on layout.** OCR merges `Patient: Elijah Wason      Age: 21` into one line, so the name regex captures "Elijah Wason Age". Patient-name F1 is 0.27 for rules and 0.95 for the trained model, which learned the context instead of the exact pattern.
- **The remaining NER errors are OCR errors, not model errors.** Nearly every miss is a digit misread: `0` read as `6` or `8` (`2625-09-28`, `1-6-@`), or a dropped zero (`40 mg` for `400 mg`). The model extracted the right span; the characters inside it were wrong.
- **So the fix is validation, not a bigger model.** Simple business rules (date must be a real past date, MRN is `MRN` + 6 digits, the strength must exist for that drug in the reference) flag those documents with no false alarms on this test set.
- **RAG drug normalisation didn't move the score here** because Tesseract read drug names correctly on these scans; it is there for noisier input (fax, handwriting), where names get garbled. Its strength check is what powers the most useful flag.
- **A small zero-shot LLM is not a drop-in replacement.** Qwen2.5-1.5B found names, prescribers, drugs and strengths about as well as the NER model (F1 0.95–0.98), but often broke the output format: `"56 years"` instead of `56`, `"Three times daily"` instead of `Thrice daily`, `"OD x 7 days"` merged into one field, `"[]"` for an empty field. Few-shot examples and output normalisation are the next step. It was also ~35 s per page on CPU versus well under a second for DistilBERT.

## v2: agentic workflow, hallucination detection, risk model, API

Added on 18 Dec 2026. Every number below comes from `reports/agent_results.json` and `reports/risk_model.json`.

```
ner -> rag -> check -> risk --(no flags, low risk)----------------------------> accept
                             \--(rule flags)--> llm_fallback -> recheck -----> accept | human_review
                             \--(no flags, high risk)-------------------------> human_review
```

- **LangGraph agent (`src/agent.py`).** A `StateGraph` with conditional routing. The fast NER model handles every document. The slow LLM runs only when a validation rule fires, and it may only replace the fields that were flagged. Each node records how long it took.
- **Hallucination detection (`src/grounding.py`).** A value counts as grounded only if it appears in the OCR text (exact match, or a fuzzy match for OCR noise). An LLM value that isn't grounded is never accepted.
- **Guardrails.** A value from the LLM must pass the grounding check and also the validation rule it originally failed.
- **Review-risk model (`src/risk_model.py`).** scikit-learn. Features: OCR confidence, NER softmax confidence, missing fields, unverified strengths and flag count. Logistic regression and random forest were compared with 5-fold stratified cross-validation on documents 210–299, which the NER model never trained on. The chosen model is saved with `pickle` to `models/risk_model.pkl`.
- **API (`src/api.py`).** FastAPI with `POST /extract` (image → JSON and route), `GET /health` and `GET /metrics` (review rate, LLM calls, values blocked, p50/p95 latency).
- **Tests (`tests/test_agent.py`).** 5 pytest tests cover the grounding check, the agent's routing with stubbed models, and the API.

### Results on the 60 held-out documents (`python src/eval_agent.py`)

Risk scores in this evaluation are out-of-fold, so no test document is scored by a model that saw it. The LLM was run live.

| | |
|---|---|
| Extraction F1 after the agent | 0.959 (P 0.962, R 0.957) |
| LLM calls | **13 instead of 60** (78% fewer); 44.3 s mean per call on CPU, p95 57.8 s |
| NER node latency | 0.076 s mean, 0.091 s p95 |
| LLM values blocked by the guardrails | 10; 1 field was fixed and accepted |
| Sent to human review | 18 of 60: 12 for rule flags, 6 for high risk |
| Error documents caught | 12 of 18 |
| Hallucination detector on all 699 zero-shot LLM values | flagged 60, of which **58 were really wrong (precision 96.7%)**; recall 30.1% (58 of 193 wrong values) |
| Risk model, 5-fold CV on 90 documents | random forest ROC-AUC **0.859** (logistic regression 0.839); recall 0.77 / precision 0.74 at a 0.5 threshold |

**What this taught me (honestly):**
- **The LLM fallback saves compute but rarely fixes anything.** Most flags come from OCR digit misreads, and the LLM copies the same wrong digits from the text, so 10 of its 11 changes were blocked. The one it fixed passed the rule, yet that document still had another error. As a result the agent caught 12 error documents, while the rule flags alone caught 13. Better OCR (or reading the image itself) is the real fix.
- **The grounding check is precise but misses a lot.** What it flags is almost always wrong, but most wrong LLM values are grounded: the right text in the wrong field, or an OCR error copied faithfully. Catching those needs field-level checks.
- **The risk model looked good in cross-validation but added only false alarms here.** All 6 documents it sent to review on the test split were actually correct. With only 90 training documents (30 errors), it needs more data, or a threshold tuned for precision, before anyone relies on it.

## Why synthetic data

Real prescriptions and clinical forms contain protected health information (PHI), so they can't be used in a public project. `data/generate.py` creates 300 documents (prescriptions and clinical forms such as referral and prior-authorization requests) with fake values from Faker and a 60-drug reference list, seven fonts, a handwriting-style signature, skew, blur, noise and fax streaks. The seed is fixed, so the dataset is reproducible.

## Labelling

Labels are produced by projecting each document's ground-truth values onto the OCR words with fuzzy matching (BIO tags), so the model trains on the *noisy* OCR text it will see in production. The projection finds 97.9% of fields. `reports/label_review_sample.csv` holds a 30-document sample (372 spans) checked by hand against the images: **362 correct (97.3%)**. 9 of the 10 errors are one systematic bug (when the prescriber's name sits on the header line, the span also captures the trailing comma) and 1 is a truncated name; 4 fields on the page got no label, and 5 correct spans carry OCR typos (noted in the file).

Split: documents 0–209 train, 210–239 validation, 240–299 held-out test.

## Run it

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt          # plus Tesseract: winget install UB-Mannheim.TesseractOCR

python data/generate.py 300              # synthetic documents + labels
python src/run_ocr.py tesseract          # OCR all documents (cached)
python src/train_ner.py                  # fine-tune DistilBERT (~9 min on CPU)
python src/evaluate.py                   # rules vs NER vs NER+RAG, review routing
python src/evaluate.py --llm             # + LangChain LLM extractor (~35 min on CPU)

python src/pipeline.py samples/doc_0268.png   # one document → JSON
streamlit run app.py                          # demo app

python src/risk_model.py                 # train + pickle the review-risk model
python src/eval_agent.py                 # LangGraph agent on the test set (LLM only on flagged docs)
python src/agent.py samples/doc_0268.png # one document through the agent
uvicorn api:app --app-dir src --port 8000     # REST API: /extract, /health, /metrics
python -m pytest tests -q
```

Example output (a badly scanned document, correctly sent to review):

```json
{
  "ocr_confidence": 0.912,
  "needs_review": true,
  "review_flags": ["date", "med[0].strength", "med[0].frequency", "med[1].strength"],
  "patient_name": "Pratyush Hora",
  "date": "27-63-2026",
  "medications": [{"drug": "Cefixime", "strength": "40@ mg", "frequency": "1-6-@", "duration": "7 days", "strength_verified": false}]
}
```

## Project layout

| File | What it does |
|---|---|
| `data/generate.py` | Synthetic prescriptions and clinical forms with ground truth |
| `src/ocr.py` | OpenCV denoise, projection-profile deskew, adaptive threshold; Tesseract and EasyOCR |
| `src/common.py` | Field schema, BIO auto-labelling, field-level precision/recall/F1 |
| `src/rules.py` | Regex baseline |
| `src/train_ner.py` | Hugging Face `Trainer` fine-tuning of `distilbert-base-cased` (PyTorch) |
| `src/rag.py` | LangChain + FAISS index over the drug reference (MiniLM embeddings) |
| `src/llm_extract.py` | LangChain prompt template + retrieved context → local LLM → JSON |
| `src/pipeline.py` | End-to-end extraction and validation flags |
| `src/evaluate.py` | Comparison on the held-out test set |
| `src/grounding.py` | Hallucination detection: is each value present in the OCR text? |
| `src/risk_model.py` | scikit-learn review-risk model, CV model selection, pickle |
| `src/agent.py` | LangGraph agentic workflow with LLM fallback, guardrails and per-node latency |
| `src/eval_agent.py` | Agent evaluation: routing, LLM calls, latency, hallucination detector |
| `src/api.py` | FastAPI service with monitoring metrics |
| `tests/` | pytest |
| `app.py` | Streamlit demo |

## Next steps

- Few-shot prompting and output normalisation for the LLM extractor (the hybrid that calls the LLM only on flagged documents is now built: see v2).
- Field-level checks to raise the hallucination detector's recall, and more data for the risk model.
- Layout-aware models (LayoutLMv3) that use word positions as well as text.
- A harder test set with handwriting and fax degradation, where the RAG normalisation should start to matter.
