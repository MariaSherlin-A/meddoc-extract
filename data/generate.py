"""Generate synthetic scanned healthcare documents with ground-truth labels.

Real prescriptions and clinical forms contain protected health information (PHI),
so this project trains and evaluates on synthetic documents. Every value is fake
(Faker + a public drug list), but the layouts, fonts and scan noise imitate what a
digital mailroom receives: printed prescriptions and filled-in clinical forms.

Output:
  data/docs/<id>.png   the "scanned" image
  data/labels.jsonl    one line per document: id, doc_type, fields{...}, text
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "docs"
FONTS = ["arial.ttf", "calibri.ttf", "times.ttf", "verdana.ttf", "tahoma.ttf", "georgia.ttf", "consola.ttf"]
FONT_DIR = Path("C:/Windows/Fonts")

fake = Faker("en_IN")
DRUGS = pd.read_csv(ROOT / "drug_reference.csv")
FREQS = ["1-0-1", "1-1-1", "0-0-1", "1-0-0", "Once daily", "Twice daily", "Thrice daily", "At bedtime", "BD", "TDS", "OD", "SOS"]
DURATIONS = ["3 days", "5 days", "7 days", "10 days", "14 days", "1 month", "2 weeks", "3 months"]
DIAGNOSES = ["Type 2 diabetes mellitus", "Essential hypertension", "Acute pharyngitis", "Urinary tract infection",
             "Bronchial asthma", "Hypothyroidism", "Migraine", "Gastroesophageal reflux disease", "Osteoarthritis knee",
             "Allergic rhinitis", "Iron deficiency anaemia", "Viral fever", "Lower back pain", "Dyslipidaemia"]
CLINICS = ["Care Clinic", "Health Centre", "Medical Centre", "Hospital", "Family Clinic", "Multispeciality Clinic"]
PREFIX = {"Tablet": "Tab.", "Capsule": "Cap.", "Syrup": "Syr.", "Injection": "Inj.", "Inhaler": "Inh."}


def font(name, size):
    return ImageFont.truetype(str(FONT_DIR / name), size)


def pick_drug():
    row = DRUGS.sample(1).iloc[0]
    return {
        "drug": row.drug,
        "form": random.choice(row.forms.split(";")),
        "strength": random.choice(row.common_strengths.split(";")),
        "frequency": random.choice(FREQS),
        "duration": random.choice(DURATIONS),
    }


def fmt_date(d):
    return d.strftime(random.choice(["%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%Y-%m-%d"]))


def prescription():
    doc = fake.name()
    fields = {
        "patient_name": fake.name(),
        "patient_age": str(random.randint(2, 88)),
        "date": fmt_date(fake.date_between("-2y", "today")),
        "prescriber": "Dr. " + doc,
        "medications": [pick_drug() for _ in range(random.randint(1, 3))],
    }
    lines = [
        ("title", f"{fake.last_name()} {random.choice(CLINICS)}"),
        ("small", f"{fake.street_address()}, {fake.city()}  |  Ph: {fake.phone_number()}"),
        ("body", f"{fields['prescriber']}, MBBS, MD"),
        ("small", f"Reg. No: {random.choice(['TN','KA','MH','DL'])}/{random.randint(10000, 99999)}"),
        ("rule", ""),
        ("body", f"Patient: {fields['patient_name']}        Age: {fields['patient_age']} yrs        Sex: {random.choice(['M','F'])}"),
        ("body", f"Date: {fields['date']}"),
        ("big", "Rx"),
    ]
    for i, m in enumerate(fields["medications"], 1):
        lines.append(("body", f"{i}. {PREFIX[m['form']]} {m['drug']} {m['strength']}"))
        lines.append(("indent", f"{m['frequency']}  x  {m['duration']}"))
    lines += [("gap", ""), ("small", random.choice(["Review after 1 week.", "Take after food.", "Drink plenty of fluids.", ""])),
              ("sign", fields["prescriber"])]
    return fields, lines


def clinical_form():
    m = pick_drug()
    fields = {
        "patient_name": fake.name(),
        "patient_age": str(random.randint(18, 88)),
        "date": fmt_date(fake.date_between("-2y", "today")),
        "prescriber": "Dr. " + fake.name(),
        "mrn": f"MRN{random.randint(100000, 999999)}",
        "diagnosis": random.choice(DIAGNOSES),
        "medications": [m],
    }
    title = random.choice(["PATIENT REFERRAL FORM", "CLINICAL SUMMARY", "PRIOR AUTHORIZATION REQUEST", "OUTPATIENT RECORD"])
    lines = [
        ("title", title),
        ("small", f"{fake.company()} {random.choice(CLINICS)}"),
        ("rule", ""),
        ("body", f"Patient Name: {fields['patient_name']}"),
        ("body", f"Age: {fields['patient_age']}        MRN: {fields['mrn']}"),
        ("body", f"Date of Visit: {fields['date']}"),
        ("body", f"Diagnosis: {fields['diagnosis']}"),
        ("body", f"Medication Requested: {m['drug']} {m['strength']} {m['form']}"),
        ("body", f"Frequency: {m['frequency']}        Duration: {m['duration']}"),
        ("body", f"Treating Physician: {fields['prescriber']}"),
        ("gap", ""),
        ("small", "I certify that the above information is accurate."),
        ("sign", fields["prescriber"]),
    ]
    return fields, lines


def render(lines):
    W, H = 1240, 1754  # A4 at 150 dpi
    img = Image.new("L", (W, H), random.randint(235, 255))
    d = ImageDraw.Draw(img)
    base = random.choice(FONTS)
    size = random.randint(26, 34)
    x0, y = random.randint(70, 140), random.randint(70, 140)
    text_lines = []
    for kind, txt in lines:
        if kind == "rule":
            d.line([(x0, y + 10), (W - x0, y + 10)], fill=60, width=2); y += 30; continue
        if kind == "gap":
            y += 40; continue
        f = {"title": font(base, size + 14), "big": font("timesbd.ttf", size + 20), "small": font(base, size - 8),
             "sign": font("segoepr.ttf", size), "body": font(base, size), "indent": font(base, size - 2)}[kind]
        x = x0 + (60 if kind == "indent" else 0)
        if kind == "sign":
            x = W - x0 - 420
        d.text((x, y), txt, font=f, fill=random.randint(0, 50))
        text_lines.append(txt)
        y += int(f.size * 1.6)
    return img, "\n".join(text_lines)


def scan_noise(img):
    img = img.rotate(random.uniform(-2.5, 2.5), expand=False, fillcolor=245, resample=Image.BICUBIC)
    if random.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.1)))
    a = np.asarray(img).astype(np.float32)
    a += np.random.normal(0, random.uniform(3, 14), a.shape)
    if random.random() < 0.3:  # faint fax-style streaks
        for _ in range(random.randint(1, 4)):
            r = random.randint(0, a.shape[0] - 3); a[r:r + 2] -= random.randint(20, 60)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def main(n=300, seed=7):
    random.seed(seed); np.random.seed(seed); Faker.seed(seed)
    OUT.mkdir(exist_ok=True)
    with open(ROOT / "labels.jsonl", "w", encoding="utf-8") as fh:
        for i in range(n):
            kind = "prescription" if random.random() < 0.65 else "clinical_form"
            fields, lines = prescription() if kind == "prescription" else clinical_form()
            img, text = render(lines)
            doc_id = f"doc_{i:04d}"
            scan_noise(img).save(OUT / f"{doc_id}.png")
            fh.write(json.dumps({"id": doc_id, "doc_type": kind, "fields": fields, "text": text}) + "\n")
    print(f"wrote {n} documents to {OUT}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
