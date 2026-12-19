"""End-to-end OCR pipeline: preprocessing -> EasyOCR -> structured result."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np

from .engine import Block, OcrEngine, blocks_to_text


@dataclass
class OcrResult:
    text: str
    blocks: List[Block]
    timings_ms: dict = field(default_factory=dict)
    image_shape: tuple = (0, 0)
    preprocessed: bool = False

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "blocks": [
                {"text": b.text, "confidence": round(b.confidence, 3),
                 "box": [[round(x, 1), round(y, 1)] for x, y in b.box]}
                for b in self.blocks
            ],
            "timings_ms": {k: round(v, 1) for k, v in self.timings_ms.items()},
            "image_shape": self.image_shape,
            "preprocessed": self.preprocessed,
        }


def load_image(source) -> np.ndarray:
    """Accept a path or an RGB/gray ndarray; return BGR ndarray."""
    if isinstance(source, (str, Path)):
        img = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"cannot read image: {source}")
        return img
    arr = np.asarray(source)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    return arr


def extract_text(source,
                 langs: Sequence[str] = ("ar", "en"),
                 preprocess_enabled: bool = True,
                 min_confidence: float = 0.25,
                 engine: Optional[OcrEngine] = None) -> OcrResult:
    """OCR an image (path or ndarray) and return structured results.

    `preprocess_enabled` runs the OpenCV chain (grayscale, conditional
    upscale, denoise, deskew) before the detector — see the benchmark for
    when it helps.
    """
    img = load_image(source)
    result = OcrResult(text="", blocks=[], image_shape=tuple(img.shape[:2][::-1]),
                       preprocessed=preprocess_enabled)

    t0 = time.perf_counter()
    work = img
    if preprocess_enabled:
        from .preprocessing import preprocess

        gray = preprocess(img)
        work = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    result.timings_ms["preprocess"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    eng = engine or OcrEngine(langs=langs)
    result.blocks = eng.read(work, min_confidence=min_confidence)
    result.timings_ms["ocr"] = (time.perf_counter() - t0) * 1000
    result.text = blocks_to_text(result.blocks)
    return result


def draw_blocks(source, blocks: Sequence[Block], out_path=None):
    """Render detection boxes + text labels on the image (PIL, Arabic-aware)."""
    from PIL import Image, ImageDraw, ImageFont

    img = load_image(source)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)

    font_path = Path(__file__).resolve().parents[2] / "fonts" / "Amiri-Regular.ttf"
    font = ImageFont.truetype(str(font_path), 22) if font_path.exists() else ImageFont.load_default()

    from PIL import features

    has_raqm = features.check("raqm")

    def shape(s: str) -> tuple:
        """Arabic-aware label: logical text + rtl direction when raqm is available."""
        if any("\u0600" <= c <= "\u06FF" for c in s):
            if has_raqm:
                return s, {"direction": "rtl"}
            import arabic_reshaper
            from bidi.algorithm import get_display

            return get_display(arabic_reshaper.reshape(s)), {}
        return s, {}

    for b in blocks:
        xs = [p[0] for p in b.box]
        ys = [p[1] for p in b.box]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        draw.rectangle([x1, y1, x2, y2], outline=(220, 20, 60), width=3)
        label, kw = shape(f"{b.text} ({b.confidence:.2f})")
        draw.text((x1, max(0, y1 - 26)), label, fill=(0, 90, 30), font=font, **kw)

    if out_path:
        pil.save(out_path)
    return pil
