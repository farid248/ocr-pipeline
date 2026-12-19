#!/usr/bin/env python3
"""Generate synthetic ground-truth OCR test images (English + Arabic).

Rendering uses real Arabic shaping (arabic_reshaper + bidi) with the Amiri
font, then applies controlled degradations so the benchmark can measure the
value of preprocessing:

  clean      -> ideal scan
  noise      -> gaussian sensor noise
  blur       -> gaussian blur + reduced contrast
  rotate     -> 4 degree skew (typical phone photo)
  small      -> downscaled to 45% (tiny text)

Ground truth strings live next to the images in samples.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
FONTS = REPO / "fonts"
OUT = REPO / "data" / "samples"

EN_LINES = [
    "Invoice Number 2026-0047",
    "Total Amount Due: 15,480.00 EGP",
    "Cairo International Airport, Terminal 2",
    "Deep Learning Systems Engineering Report",
    "Payment Method: Corporate Credit Card",
]
AR_LINES = [
    "جامعة الأزهر كلية الهندسة",
    "تقرير المشروع النهائي لكلية الحاسبات",
    "الذكاء الاصطناعي وتعلم الآلة",
    "القاهرة مصر الجديدة ١٥ شارع",
    "رقم الفاتورة ٢٠٢٦ ومبلغ ١٥٤٨٠ جنيه",
]
MIXED_LINES = [
    "Al-Azhar University كلية الهندسة",
    "AI Engineer المهندس فاريد محمد",
]


def render_page(lines, font_ar, font_en, w=1000, line_h=90):
    """Render text lines on a white page; returns (RGB ndarray, plain text).

    Arabic is drawn as *logical* text with `direction='rtl'` (Pillow raqm
    handles shaping + bidi). Pre-reversing with arabic_reshaper/bidi would be
    double-reversed by raqm and produce garbled glyphs.
    """
    from PIL import Image as I
    from PIL import features

    has_raqm = features.check("raqm")

    def shape_ar(text: str) -> str:
        if has_raqm:
            return text
        import arabic_reshaper
        from bidi.algorithm import get_display

        return get_display(arabic_reshaper.reshape(text))

    h = 60 + line_h * len(lines)
    img = I.new("RGB", (w, h), (252, 252, 250))
    draw = ImageDraw.Draw(img)
    plain = []
    for i, line in enumerate(lines):
        is_ar = any("\u0600" <= c <= "\u06FF" for c in line)
        font = font_ar if is_ar else font_en
        text = shape_ar(line) if is_ar else line
        kwargs = {"direction": "rtl"} if (is_ar and has_raqm) else {}
        # right-align Arabic, left-align Latin (realistic document layout)
        bbox = draw.textbbox((0, 0), text, font=font, **kwargs)
        tw = bbox[2] - bbox[0]
        x = (w - tw - 60) if is_ar else 60
        draw.text((x, 40 + i * line_h), text, fill=(20, 20, 20), font=font, **kwargs)
        plain.append(line)
    return np.asarray(img).copy(), "\n".join(plain)


def degrade(img: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "clean":
        return img
    if kind == "noise":
        noisy = img.astype(np.int16) + rng.normal(0, 22, img.shape).astype(np.int16)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if kind == "blur":
        out = cv2.GaussianBlur(img, (7, 7), 2.5)
        out = cv2.convertScaleAbs(out, alpha=0.72, beta=70)  # lower contrast
        return out
    if kind == "rotate":
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 4.0, 1.0)
        return cv2.warpAffine(img, m, (w, h), borderValue=(252, 252, 250))
    if kind == "small":
        h, w = img.shape[:2]
        small = cv2.resize(img, (int(w * 0.45), int(h * 0.45)), interpolation=cv2.INTER_AREA)
        return small
    raise ValueError(kind)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    font_ar = ImageFont.truetype(str(FONTS / "Amiri-Regular.ttf"), 52)
    font_en = ImageFont.truetype(str(FONTS / "Amiri-Regular.ttf"), 52)
    # Latin via a crisp sans font when available, else reuse Amiri (has Latin).
    dejavu = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    if Path(dejavu).exists():
        font_en = ImageFont.truetype(dejavu, 48)

    pages = {
        "en": EN_LINES,
        "ar": AR_LINES,
        "mixed": MIXED_LINES,
    }
    catalog = {}
    idx = 0
    for lang, lines in pages.items():
        base, gt = render_page(lines, font_ar, font_en)
        for kind in ("clean", "noise", "blur", "rotate", "small"):
            if lang == "mixed" and kind not in ("clean", "rotate"):
                continue
            idx += 1
            name = f"{idx:02d}_{lang}_{kind}"
            img = degrade(base, kind, rng)
            cv2.imwrite(str(OUT / f"{name}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            catalog[name] = {"lang": lang, "degradation": kind, "ground_truth": gt}

    (OUT / "samples.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2))
    print(f"wrote {len(catalog)} samples to {OUT}")
    for name, meta in catalog.items():
        print(f"  {name:24s} lang={meta['lang']:5s} deg={meta['degradation']}")


if __name__ == "__main__":
    main()
