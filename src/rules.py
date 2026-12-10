"""Rule-based baseline: regular expressions over OCR text."""
import re

NAME = r"([A-Z][A-Za-z.'\-]+(?: [A-Z][A-Za-z.'\-]+){1,3})"
DATE = r"(\d{1,2}[/-]\d{1,2}[/-]\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2} [A-Z][a-z]{2} \d{4})"
FREQ = r"(\d-\d-\d|Once daily|Twice daily|Thrice daily|At bedtime|BD|TDS|OD|SOS)"
DUR = r"(\d+ (?:days?|weeks?|months?))"
STRENGTH = r"(\d+(?:\.\d+)? ?(?:mg|mcg|IU/mL|IU))"


def first(pattern, text, flags=0):
    m = re.search(pattern, text, flags)
    return m.group(1).strip() if m else ""


def extract(text: str) -> dict:
    pred = {
        "patient_name": first(r"Patient(?: Name)?\s*:\s*" + NAME, text),
        "patient_age": first(r"Age\s*:\s*(\d{1,3})", text),
        "date": first(r"Date(?: of Visit)?\s*:\s*" + DATE, text),
        "prescriber": first(r"(Dr\. ?" + NAME[1:-1] + r")", text),
        "mrn": first(r"MRN\s*:\s*(MRN\d+)", text),
        "diagnosis": first(r"Diagnosis\s*:\s*(.+)", text),
    }
    meds = []
    # prescription style: "1. Tab. Amoxicillin 500 mg" then "1-0-1 x 5 days"
    for m in re.finditer(r"(?:Tab|Cap|Syr|Inj|Inh)\.?\s+([A-Z][A-Za-z ]+?)\s+" + STRENGTH + r"(.*\n.*)?", text):
        tail = m.group(3) or ""
        meds.append({"drug": m.group(1), "strength": m.group(2), "frequency": first(FREQ, tail), "duration": first(DUR, tail)})
    # form style: "Medication Requested: X 500 mg Tablet"
    m = re.search(r"Medication Requested\s*:\s*([A-Z][A-Za-z ]+?)\s+" + STRENGTH, text)
    if m:
        meds.append({"drug": m.group(1), "strength": m.group(2),
                     "frequency": first(r"Frequency\s*:\s*" + FREQ, text), "duration": first(r"Duration\s*:\s*" + DUR, text)})
    pred["medications"] = meds
    return pred
