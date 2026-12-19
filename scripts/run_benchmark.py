#!/usr/bin/env python3
"""Benchmark the OCR pipeline: raw vs preprocessed, per language/degradation.

Writes results/benchmark.md and annotated result images to results/annotated/.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ocr_pipeline import OcrEngine, cer, draw_blocks, extract_text  # noqa: E402

SAMPLES = REPO / "data" / "samples"
OUT_MD = REPO / "results" / "benchmark.md"
OUT_IMG = REPO / "results" / "annotated"


def main():
    catalog = json.loads((SAMPLES / "samples.json").read_text())
    OUT_IMG.mkdir(parents=True, exist_ok=True)
    engine = OcrEngine()  # shared reader (models load once)

    rows = []
    for name, meta in catalog.items():
        img_path = SAMPLES / f"{name}.jpg"
        raw = extract_text(img_path, preprocess_enabled=False, engine=engine)
        pre = extract_text(img_path, preprocess_enabled=True, engine=engine)
        rows.append({
            "name": name, "lang": meta["lang"], "deg": meta["degradation"],
            "gt": meta["ground_truth"],
            "cer_raw": cer(meta["ground_truth"], raw.text),
            "cer_pre": cer(meta["ground_truth"], pre.text),
            "conf_raw": statistics.mean([b.confidence for b in raw.blocks]) if raw.blocks else 0.0,
            "conf_pre": statistics.mean([b.confidence for b in pre.blocks]) if pre.blocks else 0.0,
            "ms_raw": raw.timings_ms.get("ocr", 0),
        })
        draw_blocks(img_path, pre.blocks, OUT_IMG / f"{name}_det.jpg")

    # ---- aggregate table ----
    def agg(lang: str, deg: str | None = None, exclude_clean: bool = False):
        sel = [r for r in rows if r["lang"] == lang
               and (deg is None or r["deg"] == deg)
               and (not exclude_clean or r["deg"] != "clean")]
        if not sel:
            return None
        return {
            "n": len(sel),
            "cer_raw": statistics.mean(r["cer_raw"] for r in sel),
            "cer_pre": statistics.mean(r["cer_pre"] for r in sel),
            "conf": statistics.mean(r["conf_pre"] for r in sel),
        }

    lines = ["# OCR benchmark — synthetic bilingual samples", ""]
    lines.append("CER = character error rate (lower is better). "
                 "`pre` = OpenCV preprocessing enabled (grayscale, conditional upscale, "
                 "denoise, deskew). Engine: EasyOCR (ar+en), CPU.")
    lines += [
        "",
        "| subset | n | CER raw | CER preprocessed | mean conf (pre) |",
        "|---|---|---|---|---|",
    ]
    for label, lang, deg, exc_clean in [
        ("English — all", "en", None, False),
        ("English — clean", "en", "clean", False),
        ("English — degraded", "en", None, True),
        ("Arabic — all", "ar", None, False),
        ("Arabic — clean", "ar", "clean", False),
        ("Arabic — degraded", "ar", None, True),
        ("Mixed", "mixed", None, False),
    ]:
        stats = agg(lang, deg, exc_clean)
        if stats:
            lines.append(f"| {label} | {stats['n']} | {stats['cer_raw']:.3f} | "
                         f"{stats['cer_pre']:.3f} | {stats['conf']:.2f} |")

    lines += ["", "## Per-sample results", "",
              "| sample | language | degradation | CER raw | CER pre |",
              "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| `{r['name']}` | {r['lang']} | {r['deg']} | "
                     f"{r['cer_raw']:.3f} | {r['cer_pre']:.3f} |")

    OUT_MD.write_text("\n".join(lines))
    print("\n".join(lines))
    good = [r for r in rows if r["cer_pre"] <= 0.15]
    print(f"\nclean-ish samples with CER(pre) <= 0.15: {len(good)}/{len(rows)}")


if __name__ == "__main__":
    main()
