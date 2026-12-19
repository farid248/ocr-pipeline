"""Gradio demo: bilingual (Arabic/English) OCR pipeline.

Run locally:
    python demo/app.py
Deploy free on Hugging Face Spaces (Gradio SDK):
    see README.md -> "Deploy the demo"
"""
import sys
from pathlib import Path

import cv2
import gradio as gr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ocr_pipeline import OcrEngine, draw_blocks, load_image  # noqa: E402
from ocr_pipeline.pipeline import extract_text  # noqa: E402

SAMPLES = sorted(str(p) for p in (REPO / "data" / "samples").glob("*.jpg"))
ENGINE = OcrEngine()  # shared reader so the model loads once


def run_ocr(image, preprocess: bool, min_conf: float):
    if image is None:
        return "", None
    img = load_image(image)                     # (path|ndarray) -> BGR ndarray
    result = extract_text(img, preprocess_enabled=preprocess,
                          min_confidence=min_conf, engine=ENGINE)
    annotated = draw_blocks(img, result.blocks)
    n_blocks = len(result.blocks)
    ms = result.timings_ms.get("ocr", 0.0)
    header = (f"**{n_blocks}** text blocks · OCR {ms:.0f} ms · "
              f"preprocessing {'ON' if preprocess else 'OFF'}\n\n---\n")
    return header + result.text, annotated


with gr.Blocks(title="Bilingual OCR Pipeline — Arabic & English") as demo:
    gr.Markdown(
        "# Bilingual OCR Pipeline (Arabic + English)\n"
        "EasyOCR + OpenCV preprocessing + automatic output-direction fixing. "
        "Upload a photo/scan or pick an example."
    )
    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="numpy", label="Input image")
            preprocess_cb = gr.Checkbox(value=True, label="Preprocessing (denoise + deskew)")
            conf_sl = gr.Slider(0.0, 0.9, value=0.25, step=0.05,
                                label="Min confidence filter")
            run_btn = gr.Button("Extract text", variant="primary")
        with gr.Column():
            text_out = gr.Markdown(label="Extracted text")
            image_out = gr.Image(type="pil", label="Detections")
    run_btn.click(run_ocr, [image_in, preprocess_cb, conf_sl], [text_out, image_out])
    if SAMPLES:
        gr.Examples(examples=[[s, True, 0.25] for s in SAMPLES[:8]],
                    inputs=[image_in, preprocess_cb, conf_sl],
                    outputs=[text_out, image_out], fn=run_ocr, cache_examples=False)


if __name__ == "__main__":
    demo.launch()
