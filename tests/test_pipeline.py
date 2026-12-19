"""Tests for the OCR pipeline.

Run:  python -m pytest tests/ -v
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ocr_pipeline import (OcrEngine, accuracy, cer, extract_text,  # noqa: E402
                           fix_visual_arabic, levenshtein)
from ocr_pipeline.engine import detect_direction  # noqa: E402
from ocr_pipeline.preprocessing import (binarize, deskew, estimate_skew,  # noqa: E402
                                         rotate, to_grayscale, upscale_if_small)

SAMPLES = REPO / "data" / "samples"
CATALOG = json.loads((SAMPLES / "samples.json").read_text())


@pytest.fixture(scope="session")
def engine():
    return OcrEngine()


# ---------- metrics ----------

def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("abc", "abc") == 0


def test_cer_bounds_and_accuracy():
    assert cer("abc", "abc") == 0.0
    assert accuracy("abc", "abc") == 1.0
    assert 0.0 < cer("abc", "abd") < 1.0
    assert accuracy("abc", "xyz") == 0.0


# ---------- Arabic direction handling ----------

def test_fix_visual_arabic_pure():
    assert fix_visual_arabic("ةسدنهلا ةيلك") == "كلية الهندسة"


def test_fix_visual_arabic_keeps_latin_runs():
    out = fix_visual_arabic("Al-Azhar University ةسدنهلا ةيلك")
    assert "كلية الهندسة" in out
    assert "Al-Azhar University" in out


def test_fix_visual_arabic_digit_runs_not_flipped():
    # In real visual-order text, embedded digit runs already read LTR
    # (bidi keeps numbers LTR inside RTL text). After fixing the Arabic
    # runs, the digits must still read ٢٠٢٦ — not be flipped to ٦٢٠٢.
    out = fix_visual_arabic("ةنس ٢٠٢٦ ةعماج")
    assert "جامعة" in out and "سنة" in out
    assert "٢٠٢٦" in out and "٦٢٠٢" not in out


@pytest.mark.parametrize("text,expected", [
    ("كلية الهندسة", "logical"),
    ("تقرير المشروع النهائي", "logical"),
    ("ةسدنهلا ةيلك", "visual"),
    ("يئاهنلا عورشملا ريرقت", "visual"),
    ("Invoice 2026", "logical"),
])
def test_detect_direction(text, expected):
    assert detect_direction(text) == expected


# ---------- preprocessing ----------

def test_to_grayscale():
    rgb = np.zeros((10, 10, 3), np.uint8)
    assert to_grayscale(rgb).shape == (10, 10)


def test_upscale_small_images():
    small = np.full((40, 100), 255, np.uint8)
    out = upscale_if_small(small)
    assert out.shape[0] >= 96


def test_binarize_output_is_binary():
    gray = np.random.randint(0, 255, (60, 60), np.uint8)
    out = binarize(gray)
    assert set(np.unique(out)).issubset({0, 255})


def test_deskew_recovers_rotation():
    rng = np.random.default_rng(0)
    # synthetic "document": dense rows of word-like horizontal strokes
    page = np.full((400, 700), 255, np.uint8)
    for y in range(40, 400, 36):
        x = 20
        while x < 660:
            w = int(rng.integers(25, 60))          # word length
            page[y: y + 14, x: x + w] = 10         # solid "word"
            x += w + 12                            # word spacing
    skewed = rotate(page, 4.0)
    # estimate returns the *cancelling* angle: -4 for a +4 skew
    angle = estimate_skew(skewed)
    assert abs(angle - (-4.0)) < 1.0, f"estimated {angle}"
    fixed = deskew(skewed)
    assert abs(estimate_skew(fixed)) < 1.0


# ---------- end-to-end (real OCR, ~2-4 s per image on CPU) ----------

def test_extract_text_structure(engine):
    r = extract_text(SAMPLES / "01_en_clean.jpg", engine=engine)
    assert isinstance(r.text, str) and len(r.text) > 10
    assert r.blocks and all(b.confidence >= 0.25 for b in r.blocks)
    assert "timings_ms" in r.to_dict() and "ocr" in r.timings_ms


def test_english_clean_accuracy(engine):
    r = extract_text(SAMPLES / "01_en_clean.jpg", engine=engine)
    gt = CATALOG["01_en_clean"]["ground_truth"]
    assert accuracy(gt, r.text) > 0.9


def test_arabic_clean_accuracy(engine):
    r = extract_text(SAMPLES / "06_ar_clean.jpg", engine=engine)
    gt = CATALOG["06_ar_clean"]["ground_truth"]
    assert accuracy(gt, r.text) > 0.9


def test_rotated_english_needs_preprocessing(engine):
    """Without deskew the 4-degree rotation wrecks English CER; with it we recover."""
    raw = extract_text(SAMPLES / "04_en_rotate.jpg", preprocess_enabled=False, engine=engine)
    pre = extract_text(SAMPLES / "04_en_rotate.jpg", preprocess_enabled=True, engine=engine)
    gt = CATALOG["04_en_rotate"]["ground_truth"]
    assert cer(gt, pre.text) < cer(gt, raw.text)
    assert accuracy(gt, pre.text) > 0.9
