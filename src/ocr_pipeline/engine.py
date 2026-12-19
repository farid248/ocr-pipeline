"""EasyOCR engine wrapper + bilingual post-processing.

Responsibilities:
  - lazy-initialise a shared EasyOCR reader (models are ~110 MB, load once)
  - convert raw detections into a typed `Block` structure
  - drop low-confidence noise
  - order blocks by reading direction: Arabic lines read right-to-left,
    Latin lines left-to-right (each visual line is classified and ordered
    accordingly, which matters for mixed bilingual documents)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]


@dataclass
class Block:
    """One detected text region."""
    text: str
    box: List[Point]          # 4 corner points (x, y), clockwise from top-left
    confidence: float
    line: int = -1             # visual line index, assigned by `order_blocks`

    @property
    def center(self) -> Point:
        xs = [p[0] for p in self.box]
        ys = [p[1] for p in self.box]
        return (sum(xs) / 4.0, sum(ys) / 4.0)

    @property
    def top_left(self) -> Point:
        return min(p[0] for p in self.box), min(p[1] for p in self.box)


ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")
# LTR runs (Latin letters, ASCII + Arabic-Indic digits, and glued punctuation)
LTR_RUN = re.compile(r"[0-9A-Za-z\u0660-\u0669][0-9A-Za-z\u0660-\u0669.,:%/\-]*")

# Frequent Arabic prefixes/suffixes used for output-direction detection.
_PREFIXES = ("وال", "بال", "فال", "كال", "ال", "لل", "و", "ف", "ب", "ل", "م", "ي")
_SUFFIXES = ("ات", "ون", "ين", "ان", "يا", "ية", "ها", "هم", "هن", "كم", "نا", "وا",
             "ة", "ي", "ه", "ا")


def _direction_score(text: str) -> int:
    """How 'logical' an Arabic string looks.

    Primary discriminator: the definite article ال appears at the START of
    words in logical text, but at the END of words in visual (reversed)
    text — because the article is the first thing a reversal moves to the
    back. We also add weaker affix evidence (common prefixes/suffixes).
    """
    words = [w for w in text.split() if ARABIC_RE.search(w)]
    score = 0
    for w in words:
        if w.startswith("ال"):
            score += 2          # article at word start -> logical
        if w.endswith("لا"):
            score -= 2          # article at word end -> visual
        if any(w.startswith(p) for p in _PREFIXES):
            score += 1
        if any(w.endswith(s) for s in _SUFFIXES):
            score += 1
    return score


def detect_direction(text: str) -> str:
    """Classify EasyOCR Arabic output as 'logical' or 'visual' (reversed).

    The Arabic recognition head can emit either order depending on how the
    text detector groups a line into blocks. We score both candidate orders
    (see `_direction_score`) and keep the more plausible one.
    """
    if not ARABIC_RE.search(text):
        return "logical"  # no Arabic letters -> nothing to fix
    if _direction_score(text) >= _direction_score(fix_visual_arabic(text)):
        return "logical"
    return "visual"


def fix_visual_arabic(text: str) -> str:
    """Restore logical order from visual-order Arabic text.

    Reverses Arabic runs (preserving their position relative to Latin text),
    then re-reverses contiguous LTR runs (digits/Latin) inside each reversed
    run so numbers keep their reading order.
    """
    ar_run = re.compile(r"[\u0600-\u06FF\u0750-\u077F](?:[\u0600-\u06FF\u0750-\u077F\s]*[\u0600-\u06FF\u0750-\u077F])?")

    def _flip_run(m):
        rev = m.group(0)[::-1].strip()
        # restore the internal space for multi-word runs
        return LTR_RUN.sub(lambda d: d.group(0)[::-1], rev)

    return ar_run.sub(_flip_run, text)


def arabic_ratio(text: str) -> float:
    """Fraction of Arabic letters in a string (ignores digits/punct)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if ARABIC_RE.match(c)) / len(letters)


class OcrEngine:
    """Thin wrapper around EasyOCR with caching of the heavy reader object."""

    _readers: dict = {}

    def __init__(self, langs: Sequence[str] = ("ar", "en"), gpu: bool = False):
        self.langs = tuple(langs)
        self.gpu = gpu

    @property
    def reader(self):
        key = (self.langs, self.gpu)
        if key not in OcrEngine._readers:
            import easyocr  # deferred: slow first import

            OcrEngine._readers[key] = easyocr.Reader(
                list(self.langs), gpu=self.gpu, verbose=False
            )
        return OcrEngine._readers[key]

    def read(self, image: np.ndarray, min_confidence: float = 0.25) -> List[Block]:
        """Run detection+recognition and return confidence-filtered blocks."""
        raw = self.reader.readtext(image, detail=1, paragraph=False)
        blocks = []
        for box, text, conf in raw:
            text = text.strip()
            if not text or conf < min_confidence:
                continue
            if ARABIC_RE.search(text) and detect_direction(text) == "visual":
                text = fix_visual_arabic(text)
            blocks.append(Block(text=text, box=[(float(p[0]), float(p[1])) for p in box],
                                confidence=float(conf)))
        return order_blocks(blocks)


def _line_of(block: Block, assigned: List[Block], tol: float = 0.6) -> int:
    """Assign blocks to visual lines by vertical overlap with previous blocks."""
    y = block.center[1]
    h = block_center_height(block)
    for other in assigned:
        oy = other.center[1]
        oh = block_center_height(other)
        if abs(y - oy) <= tol * max(h, oh, 1.0):
            return other.line
    return max((b.line for b in assigned), default=-1) + 1


def block_center_height(block: Block) -> float:
    ys = [p[1] for p in block.box]
    return max(ys) - min(ys)


def order_blocks(blocks: List[Block]) -> List[Block]:
    """Group blocks into visual lines and order each line by direction.

    Lines are ordered top -> bottom. The base direction of each line is
    taken from the *leftmost* block (like a reader's eye entering the line):
    Arabic-leftmost lines read right-to-left, Latin-leftmost lines read
    left-to-right. This handles mixed bilingual lines correctly.
    """
    assigned: List[Block] = []
    for b in sorted(blocks, key=lambda b: b.center[1]):
        b.line = _line_of(b, assigned)
        assigned.append(b)

    lines: dict[int, List[Block]] = {}
    for b in assigned:
        lines.setdefault(b.line, []).append(b)

    ordered: List[Block] = []
    for line_idx in sorted(lines):
        line_blocks = lines[line_idx]
        leftmost = min(line_blocks, key=lambda b: b.center[0])
        if arabic_ratio(leftmost.text) > 0.5:
            line_blocks.sort(key=lambda b: -b.center[0])   # RTL line
        else:
            line_blocks.sort(key=lambda b: b.center[0])    # LTR line
        ordered.extend(line_blocks)
    return ordered


def blocks_to_text(blocks: List[Block]) -> str:
    """Join ordered blocks into readable text, one visual line per row."""
    if not blocks:
        return ""
    out: List[str] = []
    current_line, last = [], blocks[0].line
    for b in blocks:
        if b.line != last:
            out.append(" ".join(current_line))
            current_line, last = [], b.line
        current_line.append(b.text)
    out.append(" ".join(current_line))
    return "\n".join(out)
