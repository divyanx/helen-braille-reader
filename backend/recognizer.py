"""
Braille recognizer — YOLOv8 cell detector + Grade-1 decoder.

Engine: snoop2head/yolov8m-braille (MIT). It detects each Braille cell and
classifies its 6-dot pattern as a string "d1d2d3d4d5d6" (validated: bit order is
dots 1..6). We cluster detections into lines/words and decode to English text.

Attribution:
  - Model:  https://huggingface.co/snoop2head/yolov8m-braille  (MIT, reused)
  - Decoder + line/word reconstruction: newly built for this hackathon
"""
from __future__ import annotations

import io
import os
from functools import lru_cache

from PIL import Image

import classical

ENGINE = "yolov8m-braille"
HF_REPO = "snoop2head/yolov8m-braille"
HF_FILE = "yolov8m.pt"

# --- English Braille Grade 1: dot-set -> character -----------------------------
# dots numbered 1..6 as:  1 4 / 2 5 / 3 6
_LETTER_DOTS = {
    "a": {1}, "b": {1, 2}, "c": {1, 4}, "d": {1, 4, 5}, "e": {1, 5},
    "f": {1, 2, 4}, "g": {1, 2, 4, 5}, "h": {1, 2, 5}, "i": {2, 4}, "j": {2, 4, 5},
    "k": {1, 3}, "l": {1, 2, 3}, "m": {1, 3, 4}, "n": {1, 3, 4, 5}, "o": {1, 3, 5},
    "p": {1, 2, 3, 4}, "q": {1, 2, 3, 4, 5}, "r": {1, 2, 3, 5}, "s": {2, 3, 4},
    "t": {2, 3, 4, 5}, "u": {1, 3, 6}, "v": {1, 2, 3, 6}, "w": {2, 4, 5, 6},
    "x": {1, 3, 4, 6}, "y": {1, 3, 4, 5, 6}, "z": {1, 3, 5, 6},
}
_PUNCT_DOTS = {
    ",": {2}, ";": {2, 3}, ":": {2, 5}, ".": {2, 5, 6}, "?": {2, 3, 6},
    "!": {2, 3, 5}, "'": {3}, "-": {3, 6},
}
_NUMBER_SIGN = {3, 4, 5, 6}
_CAPITAL_SIGN = {6}
_DIGIT_FROM_LETTER = {"a": "1", "b": "2", "c": "3", "d": "4", "e": "5",
                      "f": "6", "g": "7", "h": "8", "i": "9", "j": "0"}


def _pattern_to_dots(pattern: str) -> frozenset[int]:
    return frozenset(i + 1 for i, c in enumerate(pattern) if c == "1")


# pre-index: dot-set -> symbol
_DOTS_TO_CHAR: dict[frozenset[int], str] = {}
for _ch, _d in {**_LETTER_DOTS, **_PUNCT_DOTS}.items():
    _DOTS_TO_CHAR[frozenset(_d)] = _ch


def engine_name() -> str:
    return ENGINE


@lru_cache(maxsize=1)
def _load_model():
    import os
    from ultralytics import YOLO, RTDETR
    # A locally-trained model (same 64-class convention) can be dropped in via
    # one env var, replacing the default snoop2head download. Decoder unchanged.
    local = os.environ.get("BRAILLE_WEIGHTS")
    if local and os.path.exists(local):
        global ENGINE
        ENGINE = "custom:" + os.path.basename(local)
        Loader = RTDETR if "detr" in local.lower() else YOLO
        return Loader(local)
    from huggingface_hub import hf_hub_download
    weights = hf_hub_download(HF_REPO, HF_FILE)
    return YOLO(weights)


def _quality(result: dict) -> float:
    """Rank a result by coverage AND validity: cells * valid_fraction^2.
    Garbage (lots of '?'/punctuation) has low valid fraction and loses even with
    many cells; a clean, well-covered read wins."""
    text = result.get("text", "")
    nonspace = [c for c in text if not c.isspace()]
    if not nonspace:
        return 0.0
    valid_frac = sum(c.isalnum() for c in nonspace) / len(nonspace)
    return len(result.get("cells", [])) * (valid_frac ** 2)


def recognize(image_bytes: bytes) -> dict:
    """Hybrid: run the neural detector AND the classical dot reader, return the
    higher-quality result. Classical wins on high-contrast/printed Braille (where
    YOLO is brittle to scale/style); neural wins on embossed pages."""
    neural = _recognize_neural(image_bytes)
    try:
        clf = classical.recognize_classical(image_bytes, _decode_dets)
    except Exception:
        clf = None

    candidates = [r for r in (neural, clf) if r and r.get("cells")]
    if not candidates:
        return neural
    best = max(candidates, key=_quality)
    if _looks_like_noise(best):
        return {"text": "", "cells": [], "lines": 0, "engine": best["engine"],
                "confidence": 0.0, "orientation": 0,
                "note": "Couldn't read clearly. Use even, side lighting, hold steady, "
                        "and scan physical Braille — photographing a screen causes "
                        "interference (moiré)."}
    return best


def _looks_like_noise(result: dict) -> bool:
    """Detect garbage reads (e.g. moiré false-dots decoding to 'aaaa…'): one char
    dominating, or many cells but very few distinct characters."""
    from collections import Counter
    ns = [c for c in result.get("text", "") if not c.isspace()]
    if len(ns) < 3:
        return False
    cnt = Counter(ns)
    dominant = max(cnt.values()) / len(ns)
    cells = len(result.get("cells", []))
    lines = max(result.get("lines", 1), 1)
    if dominant > 0.5:
        return True
    if cells > 40 and len(cnt) < 6:
        return True
    # Real Braille text packs many cells per line; scattered noise (screen
    # borders, moiré) yields ~1 cell per "line" spread vertically.
    if cells > 25 and cells / lines < 1.8:
        return True
    # Mostly trivial 1-2 dot cells (a/b/c/k/l) is the signature of noise reads.
    simple = sum(1 for c in ns if c in "abck")
    if cells > 20 and simple / len(ns) > 0.7:
        return True
    return False


def _decode_dets(dets: list[dict]) -> tuple[str, list[dict]]:
    return _decode(_group_lines(_largest_cluster(_dedupe(dets))))


def _dots_to_pattern(dots: str) -> str:
    nums = {int(n) for n in dots.split("-") if n}
    return "".join("1" if i in nums else "0" for i in range(1, 7))


def recognize_multi(frames: list[bytes]) -> dict:
    """Multi-frame consensus: recognize each frame, align cells by position, and
    majority-vote each cell's pattern, keeping only cells seen in >=half the
    frames. Cancels per-frame misreads and votes out random noise/moiré."""
    import math
    from collections import Counter

    results = [recognize(fb) for fb in frames]
    results = [r for r in results if r.get("cells")]
    if not results:
        return _empty_result()
    if len(results) == 1:
        return results[0]
    n = len(results)

    # All cells in a shared normalized pseudo-pixel space (1000x1000).
    cells = []
    for r in results:
        for c in r["cells"]:
            x, y, w, h = c["bbox"]
            cells.append({"cx": (x + w / 2) * 1000, "cy": (y + h / 2) * 1000,
                          "w": max(w * 1000, 1), "h": max(h * 1000, 1),
                          "pattern": _dots_to_pattern(c["dots"])})
    if not cells:
        return max(results, key=_quality)

    med_w = sorted(c["w"] for c in cells)[len(cells) // 2]
    eps = 0.6 * med_w
    parent = list(range(len(cells)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    for i in range(len(cells)):
        for j in range(i + 1, len(cells)):
            if abs(cells[i]["cx"] - cells[j]["cx"]) <= eps and \
               abs(cells[i]["cy"] - cells[j]["cy"]) <= eps:
                parent[find(i)] = find(j)

    groups: dict[int, list[dict]] = {}
    for i in range(len(cells)):
        groups.setdefault(find(i), []).append(cells[i])

    def _med(vals):
        s = sorted(vals)
        return s[len(s) // 2]

    need = (n + 1) // 2  # majority of frames
    consensus = []
    for g in groups.values():
        if len(g) < need:
            continue
        pattern = Counter(c["pattern"] for c in g).most_common(1)[0][0]
        consensus.append({"cx": sum(c["cx"] for c in g) / len(g),
                          "cy": sum(c["cy"] for c in g) / len(g),
                          "w": _med([c["w"] for c in g]),   # keep real geometry so
                          "h": _med([c["h"] for c in g]),   # line grouping works
                          "pattern": pattern, "conf": min(1.0, len(g) / n)})
    if len(consensus) < 4:
        return max(results, key=_quality)

    text, out_cells = _decode_dets(consensus)
    for c in out_cells:                       # normalize pseudo-pixels -> [0,1]
        x, y, w, h = c["bbox"]
        c["bbox"] = [round(x / 1000, 4), round(y / 1000, 4),
                     round(w / 1000, 4), round(h / 1000, 4)]
    avg_conf = sum(c["conf"] for c in consensus) / len(consensus)
    return {"text": text, "cells": out_cells, "lines": text.count("\n") + 1,
            "engine": f"consensus-{n}frame", "confidence": round(avg_conf, 3),
            "orientation": 0, "note": None}


def _recognize_neural(image_bytes: bytes) -> dict:
    try:
        model = _load_model()
    except Exception as exc:  # engine unavailable -> honest error, not a crash
        return _error_result(f"engine load failed: {exc}")

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = _preprocess(img)
    img_w, img_h = img.size
    orientation = 0
    # augment=True = multi-scale test-time augmentation. Default imgsz with TTA
    # is the configuration that benchmarks 82–100% on real pages; forcing a high
    # imgsz or guessing rotation both regressed accuracy badly, so we don't.
    res = model.predict(img, conf=0.30, iou=0.5, verbose=False, augment=True)[0]

    dets = []
    for b in res.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        dets.append({
            "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2,
            "w": x2 - x1, "h": y2 - y1,
            "pattern": model.names[int(b.cls[0])],
            "conf": float(b.conf[0]),
        })

    if not dets:
        return _empty_result()

    dets = _dedupe(dets)
    dets = _largest_cluster(dets)   # drop scattered noise / surrounding UI
    lines = _group_lines(dets)
    text, cells = _decode(lines)
    # Normalize cell boxes to [0,1] so any client can overlay them on the image
    # (preprocessing preserves aspect ratio, so this maps onto the original too).
    for c in cells:
        x, y, w, h = c["bbox"]
        c["bbox"] = [round(x / img_w, 4), round(y / img_h, 4),
                     round(w / img_w, 4), round(h / img_h, 4)]
    avg_conf = sum(d["conf"] for d in dets) / len(dets)
    return {
        "text": text,
        "cells": cells,
        "lines": len(lines),
        "engine": ENGINE,
        "confidence": round(avg_conf, 3),
        "orientation": orientation,
        "note": None,
    }


def _preprocess(img: "Image.Image") -> "Image.Image":
    """Normalize real-world captures: upscale small frames, boost local contrast
    (CLAHE) so faint embossed-dot shadows pop, and lightly sharpen. Falls back to
    the original image if OpenCV isn't available."""
    try:
        import cv2
        import numpy as np
    except Exception:
        return img
    arr = np.array(img.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    if max(h, w) < 1600:
        s = 1600 / max(h, w)
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_CUBIC)

    # Adaptive contrast: measure how washed-out the page is and only enhance hard
    # when it's genuinely low-contrast (so normal pages aren't over-processed).
    contrast = float(gray.std())
    if contrast < 35:        # low-contrast / faded print -> flat-field + strong CLAHE
        bg = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=max(h, w) / 18)
        gray = np.clip(gray.astype(np.float32) / (bg + 1e-3) * float(bg.mean()),
                       0, 255).astype(np.uint8)
        clip = 4.0
    elif contrast < 55:
        clip = 3.0
    else:
        clip = 2.0
    gray = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(gray)
    # Edge-preserving denoise: smooths screen moiré / sensor noise while keeping
    # dot edges crisp. Safe on clean pages, big help on screen captures.
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    gray = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)
    return Image.fromarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))


def _largest_cluster(dets: list[dict]) -> list[dict]:
    """Keep only the largest spatially-connected cluster of cells, so surrounding
    UI text / scattered noise false-positives are dropped and the recognized
    region (and overlay box) covers Braille only. Normal full-page Braille forms
    one big cluster and is kept intact."""
    import math
    from collections import Counter
    if len(dets) < 8:
        return dets
    pts = [(d["cx"], d["cy"]) for d in dets]
    nns = []
    for i, (x, y) in enumerate(pts):
        best = min((math.hypot(x - x2, y - y2) for j, (x2, y2) in enumerate(pts) if j != i),
                   default=0.0)
        nns.append(best)
    med = sorted(nns)[len(nns) // 2]
    if med <= 0:
        return dets
    eps = 3.0 * med  # generous: keeps adjacent words/lines connected
    parent = list(range(len(pts)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(pts)):
        xi, yi = pts[i]
        for j in range(i + 1, len(pts)):
            if abs(xi - pts[j][0]) <= eps and abs(yi - pts[j][1]) <= eps and \
               math.hypot(xi - pts[j][0], yi - pts[j][1]) <= eps:
                parent[find(i)] = find(j)
    comp = Counter(find(i) for i in range(len(pts)))
    biggest = comp.most_common(1)[0][0]
    kept = [dets[i] for i in range(len(dets)) if find(i) == biggest]
    # only trust the filter if it keeps a clear majority (else likely a real
    # multi-block page — keep everything rather than lose content)
    return kept if len(kept) >= 0.55 * len(dets) else dets


def _dedupe(dets: list[dict]) -> list[dict]:
    """Drop near-duplicate boxes (same cell detected twice); keep highest conf."""
    dets = sorted(dets, key=lambda d: -d["conf"])
    kept: list[dict] = []
    for d in dets:
        thresh = 0.5 * d["w"]
        if any(abs(d["cx"] - k["cx"]) < thresh and abs(d["cy"] - k["cy"]) < thresh
               for k in kept):
            continue
        kept.append(d)
    return kept


def _group_lines(dets: list[dict]) -> list[list[dict]]:
    """Cluster cells into text lines, tolerant of page tilt.

    Process cells left-to-right and attach each to the line whose *rightmost so
    far* cell has the nearest y within tolerance. Comparing to the line's local
    (nearest-x) edge — not its global average — lets a line drift with the tilt,
    so slightly angled handheld photos still order correctly."""
    median_h = sorted(d["h"] for d in dets)[len(dets) // 2]
    row_tol = 0.7 * median_h
    lines: list[list[dict]] = []
    for d in sorted(dets, key=lambda d: d["cx"]):
        best, best_dy = None, row_tol
        for ln in lines:
            dy = abs(d["cy"] - ln[-1]["cy"])
            if dy <= best_dy:
                best, best_dy = ln, dy
        if best is not None:
            best.append(d)
        else:
            lines.append([d])
    for ln in lines:
        ln.sort(key=lambda d: d["cx"])
    lines.sort(key=lambda ln: sum(c["cy"] for c in ln) / len(ln))
    return lines


def _decode(lines: list[list[dict]]) -> tuple[str, list[dict]]:
    out_lines: list[str] = []
    cells_out: list[dict] = []
    for ln in lines:
        if not ln:
            continue
        widths = sorted(c["w"] for c in ln)
        cell_w = widths[len(widths) // 2]
        word_gap = 1.6 * cell_w

        chars: list[str] = []
        number_mode = False
        capital_next = False
        prev_cx = None
        for c in ln:
            if prev_cx is not None and (c["cx"] - prev_cx) > word_gap:
                chars.append(" ")
                number_mode = False
            prev_cx = c["cx"]

            dots = _pattern_to_dots(c["pattern"])
            ch = _decode_cell(dots, number_mode, capital_next)
            # update modes
            if dots == _NUMBER_SIGN:
                number_mode = True
                capital_next = False
                cells_out.append({"bbox": _bbox(c), "dots": _dots_str(dots), "char": ""})
                continue
            if dots == _CAPITAL_SIGN:
                capital_next = True
                cells_out.append({"bbox": _bbox(c), "dots": _dots_str(dots), "char": ""})
                continue
            capital_next = False
            chars.append(ch)
            cells_out.append({"bbox": _bbox(c), "dots": _dots_str(dots), "char": ch})
        out_lines.append("".join(chars).rstrip())
    text = "\n".join(l for l in out_lines if l.strip())
    return text, cells_out


def _decode_cell(dots: frozenset[int], number_mode: bool, capital_next: bool) -> str:
    if number_mode:
        base = _DOTS_TO_CHAR.get(dots, "")
        if base in _DIGIT_FROM_LETTER:
            return _DIGIT_FROM_LETTER[base]
    ch = _DOTS_TO_CHAR.get(dots, "?")
    if capital_next and ch.isalpha():
        ch = ch.upper()
    return ch


def _dots_str(dots: frozenset[int]) -> str:
    return "-".join(str(d) for d in sorted(dots)) if dots else ""


def _bbox(c: dict) -> list[float]:
    return [round(c["cx"] - c["w"] / 2, 1), round(c["cy"] - c["h"] / 2, 1),
            round(c["w"], 1), round(c["h"], 1)]


def _empty_result() -> dict:
    return {"text": "", "cells": [], "lines": 0, "engine": ENGINE, "confidence": 0.0,
            "orientation": 0, "note": "No Braille cells detected. Improve lighting/framing."}


def _error_result(msg: str) -> dict:
    return {"text": "", "cells": [], "lines": 0, "engine": ENGINE,
            "confidence": 0.0, "orientation": 0, "note": msg}
