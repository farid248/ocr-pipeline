# OCR Pipeline — Bilingual (Arabic + English)

A production-minded OCR pipeline that extracts text from photos and scans in
**Arabic, English, and mixed bilingual documents**, with OpenCV preprocessing
(denoising, deskewing, conditional upscaling) and automatic output-direction
fixing for the Arabic recognition model.

Built with **EasyOCR + OpenCV** — no cloud APIs.

## Why this project exists

Bilingual OCR looks like a solved problem until you actually run it on
Arabic documents:

1. **EasyOCR returns Arabic in *visual* order** (reversed) — sometimes per
   word, sometimes per line, depending on how the text detector groups the
   blocks. A fixed `text[::-1]` breaks mixed lines and flips numbers.
2. **Mixed bilingual lines** ("Al-Azhar University كلية الهندسة") need
   direction-aware reading order, or the output text scrambles.
3. **Degraded inputs** (blur, skew, low resolution — the normal case for
   phone photos) can wreck accuracy, but aggressive preprocessing can also
   *hurt* clean scans.

This repo handles all three, and the benchmark measures every trade-off.

## Results (synthetic ground-truth benchmark, 12 samples)

| subset | n | CER raw | CER preprocessed | mean confidence |
|---|---|---|---|---|
| English — clean | 1 | 0.029 | 0.029 | 0.72 |
| English — degraded | 4 | 0.144 | **0.046** | 0.68 |
| Arabic — all | 5 | **0.021** | 0.030 | 0.74 |
| Mixed bilingual | 2 | 0.016 | 0.016 | 0.64 |

Character Error Rate (lower = better). Full per-sample table:
[`results/benchmark.md`](results/benchmark.md).

**What the numbers say:**

- English on degraded scans improves **3.1×** with preprocessing — the
  deskew stage recovers a 4° rotation from CER 0.44 → 0.03.
- Arabic is excellent even *raw* (CER 0.021): the recognition model is strong,
  the hard part is the direction fixing (handled here, see below).
- Preprocessing is **not** free: on already-clean Arabic scans it slightly
  hurts (denoise softens glyph strokes: 0.021 → 0.030). That's why the
  pipeline ships a toggle, and the demo defaults to ON for photos.
- The deskew estimator is the **projection-profile method** (rotate at
  candidate angles, maximise the variance of row sums). An earlier
  `minAreaRect`-based version over-rotated on sparse text — the benchmark
  caught it, the tests pin the fix.

## How the Arabic direction fix works

```
raw block:  "ةسدنهلا ةيلك رهزألا ةعماج"        ← visual order
           │
           ├─ detect_direction()  scores both candidate orders against
           │   common Arabic prefixes (ال، وال، بال، …) and suffixes
           │   (ة، ات، ون، ىن، …) and keeps the more plausible one
           │
           └─ fix_visual_arabic()  reverses Arabic runs only, then
               re-reverses digit/Latin runs so "٦٢٠٢" → "٢٠٢٦"
           │
result:     "جامعة الأزهر كلية الهندسة"          ← logical order
```

Reading order for a whole page: blocks are grouped into visual lines; the
base direction of each line is taken from its **leftmost** block (Arabic
lines read right-to-left, Latin lines left-to-right), which keeps mixed
lines such as `Al-Azhar University كلية الهندسة` in the right order.

## Project layout

```
src/ocr_pipeline/
├── preprocessing.py   # grayscale, conditional upscale, bilateral denoise,
│                      # adaptive binarize, skew estimation + deskew
├── engine.py          # EasyOCR wrapper, direction detection & fixing,
│                      # bilingual reading order
├── pipeline.py        # extract_text() end-to-end + annotated visualisation
└── metrics.py         # CER / accuracy (Levenshtein)
scripts/
├── generate_test_images.py   # synthetic EN/AR/mixed ground truth with
│                             # 5 degradation types (noise, blur, skew, …)
└── run_benchmark.py           # reproduces results/benchmark.md
tests/test_pipeline.py         # 18 tests: metrics, direction fix, deskew, e2e CER
demo/app.py                    # Gradio demo
data/samples/                  # benchmark images + ground truth
results/                       # benchmark table + annotated detections
```

## Quick start

```bash
pip install -r requirements.txt          # EasyOCR downloads models on first run
```

Use the pipeline:

```python
import sys; sys.path.insert(0, "src")
from ocr_pipeline import extract_text

result = extract_text("data/samples/06_ar_clean.jpg")
print(result.text)
# جامعة الأزهر كلية الهندسة
# تقرير المشروع النهائي لكلية الحاسبات
# ...
print(result.blocks[0])          # text, box polygon, confidence
```

## Reproduce the benchmark

```bash
python scripts/generate_test_images.py
python scripts/run_benchmark.py          # -> results/benchmark.md
python -m pytest tests/ -v
```

## Demo

```bash
python demo/app.py                        # local Gradio UI
```

Deploy it free on Hugging Face Spaces (Gradio SDK):

1. Create a Space → SDK: **Gradio**
2. Upload `demo/app.py` as `app.py`, plus `src/`, `fonts/`, `demo/examples`
   (repo files, no dataset needed)
3. Add a `requirements.txt` — done.

## Known limitations

- EasyOCR's Arabic model occasionally confuses similar glyphs
  (د/ح, ب/ت) on low-quality inputs; confidence filtering mitigates it.
- Preprocessing trades accuracy on clean scans for robustness on degraded
  ones — measured, documented, and toggleable rather than assumed.
- The benchmark uses synthetic ground truth (rendered with real Arabic
  shaping via Pillow/Raqm) — real scans add perspective distortion this
  pipeline does not model.

## Author

**Farid Mohamed** — AI & Computer Vision Engineer.
Deep Learning · Object Detection · LLMs · RAG — see my other repos.
