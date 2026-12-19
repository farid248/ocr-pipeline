"""Text metrics: character error rate (CER) via Levenshtein distance."""
from __future__ import annotations


def levenshtein(a: str, b: str) -> int:
    """Classic edit distance with O(min(len)) memory."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1,          # deletion
                           cur[j - 1] + 1,       # insertion
                           prev[j - 1] + (ca != cb)))  # substitution
        prev = cur
    return prev[-1]


def cer(ground_truth: str, hypothesis: str) -> float:
    """Character Error Rate in [0, 1]; 0 = perfect match.

    Whitespace is collapsed but kept, since word segmentation carries
    information in OCR output. Arabic diacritics are not stripped — the
    engine is expected to read undiacritised text.
    """
    gt = " ".join(ground_truth.split())
    hyp = " ".join(hypothesis.split())
    if not gt:
        return 0.0 if not hyp else 1.0
    return levenshtein(gt, hyp) / len(gt)


def accuracy(ground_truth: str, hypothesis: str) -> float:
    """1 - CER, clipped to [0, 1] — convenient for reports."""
    return max(0.0, 1.0 - cer(ground_truth, hypothesis))
