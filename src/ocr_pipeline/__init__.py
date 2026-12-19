"""ocr_pipeline — bilingual (Arabic/English) OCR with OpenCV preprocessing.

Public API:
    from ocr_pipeline import extract_text, OcrEngine, cer
"""
from .engine import (Block, OcrEngine, arabic_ratio, blocks_to_text, fix_visual_arabic,
                     order_blocks)
from .metrics import accuracy, cer, levenshtein
from .pipeline import OcrResult, draw_blocks, extract_text, load_image
from .preprocessing import (binarize, denoise, deskew, estimate_skew, preprocess,
                            rotate, to_grayscale, upscale_if_small)

__version__ = "1.0.0"

__all__ = [
    "Block", "OcrEngine", "OcrResult", "arabic_ratio", "blocks_to_text",
    "order_blocks", "cer", "accuracy", "levenshtein", "extract_text",
    "draw_blocks", "load_image", "preprocess", "binarize", "denoise",
    "deskew", "estimate_skew", "rotate", "to_grayscale", "upscale_if_small",
    "__version__",
]
