"""OCR stage: OpenCV preprocessing + Tesseract or EasyOCR.

Both engines return the same shape: a list of lines, each a list of words with
confidence, so the rest of the pipeline does not care which engine ran.
"""
from __future__ import annotations

import os
import shutil
from functools import lru_cache

import cv2
import numpy as np

TESSERACT_PATHS = [r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                   os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")]


def estimate_skew(gray: np.ndarray, max_angle: float = 5.0, step: float = 0.25) -> float:
    """Projection-profile deskew: when text lines are horizontal, the row sums of
    ink are spiky (high variance). Try small angles and keep the spikiest."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25)
    ink = (small < 160).astype(np.float32)
    h, w = ink.shape
    best, best_score = 0.0, -1.0
    for a in np.arange(-max_angle, max_angle + step, step):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        score = cv2.warpAffine(ink, M, (w, h)).sum(axis=1).var()
        if score > best_score:
            best, best_score = float(a), score
    return best


def preprocess(path: str) -> np.ndarray:
    """Grayscale -> denoise -> deskew -> adaptive threshold."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.fastNlMeansDenoising(img, h=12)
    angle = estimate_skew(img)
    if abs(angle) > 0.2:
        h, w = img.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)
    img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)
    return img


def _tesseract_cmd():
    found = shutil.which("tesseract") or next((p for p in TESSERACT_PATHS if os.path.exists(p)), None)
    if not found:
        raise RuntimeError("Tesseract not found. Install it (winget install UB-Mannheim.TesseractOCR).")
    return found


def tesseract_ocr(img: np.ndarray) -> list[list[dict]]:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd()
    d = pytesseract.image_to_data(img, config="--oem 1 --psm 4", output_type=pytesseract.Output.DICT)
    lines: dict[tuple, list] = {}
    for i, word in enumerate(d["text"]):
        if word.strip() and float(d["conf"][i]) >= 0:
            key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            lines.setdefault(key, []).append({"text": word, "conf": float(d["conf"][i]) / 100, "x": d["left"][i]})
    return [sorted(v, key=lambda w: w["x"]) for _, v in sorted(lines.items())]


@lru_cache(maxsize=1)
def _easyocr_reader():
    import easyocr
    return easyocr.Reader(["en"], gpu=False, verbose=False)


def easyocr_ocr(img: np.ndarray) -> list[list[dict]]:
    res = _easyocr_reader().readtext(img, paragraph=False)
    # group detections into lines by vertical centre
    items = sorted(((b[0][1] + b[2][1]) / 2, b[0][0], t, c) for b, t, c in res)
    lines, cur, last_y = [], [], None
    for y, x, t, c in items:
        if last_y is not None and abs(y - last_y) > 18:
            lines.append(sorted(cur, key=lambda w: w["x"])); cur = []
        cur += [{"text": w, "conf": float(c), "x": float(x)} for w in t.split()]
        last_y = y
    if cur:
        lines.append(sorted(cur, key=lambda w: w["x"]))
    return lines


def ocr(path: str, engine: str = "tesseract") -> dict:
    img = preprocess(path)
    lines = tesseract_ocr(img) if engine == "tesseract" else easyocr_ocr(img)
    text = "\n".join(" ".join(w["text"] for w in ln) for ln in lines)
    confs = [w["conf"] for ln in lines for w in ln]
    return {"text": text, "lines": lines, "mean_conf": float(np.mean(confs)) if confs else 0.0}
