"""Fine-tune a Hugging Face token-classification model (PyTorch) on OCR words.

Labels come from bio_tags(): gold field values are fuzzy-matched onto the OCR
words, so the model learns to find fields in *noisy* OCR text, not clean text.
Split: docs 0-209 train, 210-239 validation, 240-299 held-out test.
"""
import json

import numpy as np
import torch
from datasets import Dataset
from seqeval.metrics import f1_score
from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification,
                          Trainer, TrainingArguments)

from common import DATA, LABEL2ID, LABELS, ROOT, bio_tags, load_labels

BASE = "distilbert-base-cased"
OUT = ROOT / "models" / "ner"
TRAIN, VAL = range(0, 210), range(210, 240)


def build_rows(engine="tesseract"):
    gold = {d["id"]: d for d in load_labels()}
    rows = []
    for line in open(DATA / f"ocr_{engine}.jsonl", encoding="utf-8"):
        o = json.loads(line)
        words = [w["text"] for ln in o["lines"] for w in ln]
        rows.append({"id": o["id"], "words": words, "tags": bio_tags(words, gold[o["id"]]["fields"])})
    return rows


def main():
    torch.manual_seed(7)
    rows = build_rows()
    idx = {r["id"]: r for r in rows}
    split = lambda rng: [idx[f"doc_{i:04d}"] for i in rng]
    tok = AutoTokenizer.from_pretrained(BASE)

    def encode(batch):
        enc = tok(batch["words"], is_split_into_words=True, truncation=True, max_length=512)
        enc["labels"] = []
        for i, tags in enumerate(batch["tags"]):
            prev, lab = None, []
            for wid in enc.word_ids(i):
                lab.append(-100 if wid is None or wid == prev else LABEL2ID[tags[wid]])
                prev = wid
            enc["labels"].append(lab)
        return enc

    ds = {k: Dataset.from_list(split(r)).map(encode, batched=True, remove_columns=["id", "words", "tags"])
          for k, r in (("train", TRAIN), ("val", VAL))}

    def metrics(p):
        preds = np.argmax(p.predictions, -1)
        t, pr = [], []
        for ps, ls in zip(preds, p.label_ids):
            t.append([LABELS[l] for l in ls if l != -100])
            pr.append([LABELS[x] for x, l in zip(ps, ls) if l != -100])
        return {"entity_f1": f1_score(t, pr)}

    model = AutoModelForTokenClassification.from_pretrained(
        BASE, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)
    args = TrainingArguments(output_dir=str(ROOT / "models" / "ckpt"), num_train_epochs=8, learning_rate=5e-5,
                             per_device_train_batch_size=8, eval_strategy="epoch", save_strategy="epoch",
                             load_best_model_at_end=True, metric_for_best_model="entity_f1", save_total_limit=1,
                             logging_steps=20, report_to=[], seed=7)
    trainer = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["val"],
                      data_collator=DataCollatorForTokenClassification(tok), compute_metrics=metrics)
    trainer.train()
    print("validation:", trainer.evaluate())
    trainer.save_model(str(OUT)); tok.save_pretrained(str(OUT))


if __name__ == "__main__":
    main()
