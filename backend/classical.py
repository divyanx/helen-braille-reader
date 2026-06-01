"""
Classical (non-neural) Braille reader for HIGH-CONTRAST braille (printed charts,
labels, digital renders) — where dots are dark and distinct. Scale- and
style-invariant: it finds the dots and reads the 2x3 cell grid directly, which is
exactly the regime the YOLO model is weak in (it was trained on ~23px embossed
cells and is brittle to large/printed dots).

Pipeline: Otsu binarize -> blob/dot detection -> per-line cell segmentation by
dot spacing -> 6-dot pattern -> reuse the shared decoder.
"""
from __future__ import annotations

import io
import statistics

from PIL import Image


def detect_dots(pil: "Image.Image"):
    import cv2
    import numpy as np
    g = np.array(pil.convert("L"))
    # Boost local contrast so faded / low-contrast printed dots threshold cleanly.
    if float(g.std()) < 55:
        g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, stats, cent = cv2.connectedComponentsWithStats(th, 8)
    areas = [stats[i, cv2.CC_STAT_AREA] for i in range(1, n)]
    if not areas:
        return [], 0.0
    med = float(np.median(areas))
    dots = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        if 0.3 * med < a < 3.5 * med and 0.45 < w / max(h, 1) < 2.2:
            dots.append((float(cent[i][0]), float(cent[i][1]), (w + h) / 2))
    diam = statistics.median([d[2] for d in dots]) if dots else 0.0
    return dots, diam


def _intra_pitch(dots):
    """Median nearest-neighbour distance ≈ intra-cell dot spacing p."""
    import math
    if len(dots) < 2:
        return 0.0
    nns = []
    for i, (x, y, _) in enumerate(dots):
        best = 1e18
        for j, (x2, y2, _) in enumerate(dots):
            if i == j:
                continue
            d = math.hypot(x - x2, y - y2)
            if d < best:
                best = d
        nns.append(best)
    return statistics.median(nns)


def recognize_classical(image_bytes: bytes, decode_fn) -> dict | None:
    """Returns a result dict, or None if the image doesn't look high-contrast
    enough for classical reading (caller should fall back to the neural model)."""
    pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    dots, diam = detect_dots(pil)
    if len(dots) < 6:
        return None
    p = _intra_pitch(dots)
    if p <= 0:
        return None

    # 1) cluster into text lines by y (gap > 1.5p separates lines)
    dots_sorted = sorted(dots, key=lambda d: d[1])
    lines = []
    cur = [dots_sorted[0]]
    for d in dots_sorted[1:]:
        if d[1] - cur[-1][1] > 1.6 * p:
            lines.append(cur)
            cur = [d]
        else:
            cur.append(d)
    lines.append(cur)

    cells_out = []
    text_lines = []
    for ln in lines:
        line_cells = _segment_line(ln, p)
        if not line_cells:
            continue
        chars = []
        for (cx, cy, dots_set) in line_cells:
            pattern = "".join("1" if k in dots_set else "0" for k in range(1, 7))
            chars.append((cx, cy, pattern))
        text_lines.append(chars)

    # Hand off to the shared decoder by faking the detection structure.
    dets = []
    for chars in text_lines:
        for cx, cy, pattern in chars:
            dets.append({"cx": cx, "cy": cy, "w": p, "h": 2 * p,
                         "pattern": pattern, "conf": 0.9})
    if len(dets) < 4:
        return None
    text, cells = decode_fn(dets)
    # normalize bboxes
    W, H = pil.size
    for c in cells:
        x, y, w, h = c["bbox"]
        c["bbox"] = [round(x / W, 4), round(y / H, 4), round(w / W, 4), round(h / H, 4)]
    return {"text": text, "cells": cells, "lines": len(text_lines),
            "engine": "classical-cv", "confidence": 0.9, "orientation": 0,
            "note": None, "dot_count": len(dots)}


def _segment_line(line_dots, p):
    """Split one text line of dots into Braille cells.

    A cell is two columns (offset ~p) x three rows (offset ~p). Cells are
    separated horizontally by a gap larger than the intra-cell column gap."""
    line_dots = sorted(line_dots, key=lambda d: d[0])
    y_top = min(d[1] for d in line_dots)

    # group by x into cells: new cell when x-gap > 1.4p
    cells = []
    cur = [line_dots[0]]
    for d in line_dots[1:]:
        if d[0] - cur[-1][0] > 1.4 * p:
            cells.append(cur)
            cur = [d]
        else:
            cur.append(d)
    cells.append(cur)

    out = []
    for group in cells:
        gx0 = min(d[0] for d in group)
        dot_nums = set()
        for (x, y, _) in group:
            col = 0 if (x - gx0) < 0.6 * p else 1            # left/right column
            row = max(0, min(2, round((y - y_top) / p)))     # 0,1,2
            dot_nums.add(col * 3 + row + 1)                  # 1..3 left, 4..6 right
        cx = sum(d[0] for d in group) / len(group)
        cy = sum(d[1] for d in group) / len(group)
        out.append((cx, cy, dot_nums))
    return out
