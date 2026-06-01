"""
Evaluation harness: runs the recognizer on a test set and emits an HTML report
showing, per image: input, annotated model detections, ground-truth text, model
output, and similarity. Run: ./.venv/bin/python eval_report.py
"""
import base64
import glob
import io
import difflib

from PIL import Image, ImageDraw
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

import recognizer

MODEL = YOLO(hf_hub_download("snoop2head/yolov8m-braille", "yolov8m.pt"))


def mask_to_str(mask):
    return "".join("1" if (mask >> i) & 1 else "0" for i in range(6))


def gt_from_csv(csv_path, W, H):
    """Build ground-truth cells from an Angelina CSV, decoded with our own
    decoder so it's an apples-to-apples (English-transliteration) target."""
    cells = []
    for line in open(csv_path):
        p = line.strip().split(";")
        if len(p) < 5:
            continue
        cx = (float(p[0]) + float(p[2])) / 2 * W
        cy = (float(p[1]) + float(p[3])) / 2 * H
        w = (float(p[2]) - float(p[0])) * W
        h = (float(p[3]) - float(p[1])) * H
        pat = mask_to_str(int(p[4]))
        cells.append({"cx": cx, "cy": cy, "w": w, "h": h, "pattern": pat, "conf": 1.0})
    lines = recognizer._group_lines(cells)
    text, _ = recognizer._decode(lines)
    return text


def annotate(pil):
    """Run the model the same way recognizer does (preprocess + best orientation)
    and draw the detection boxes for visualization."""
    img = recognizer._preprocess(pil)
    best = None
    for rot in (0, 90, 180, 270):
        rimg = img if rot == 0 else img.rotate(-rot, expand=True)
        r = MODEL.predict(rimg, imgsz=1600, conf=0.30, iou=0.5, verbose=False)[0]
        score = sum(float(b.conf[0]) for b in r.boxes)
        if best is None or score > best[0]:
            best = (score, rimg.copy(), r)
    _, rimg, res = best
    d = ImageDraw.Draw(rimg)
    for b in res.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        d.rectangle([x1, y1, x2, y2], outline=(255, 40, 40), width=3)
    return rimg, len(res.boxes)


def b64(pil, maxw=520):
    pil = pil.convert("RGB")
    if pil.width > maxw:
        pil = pil.resize((maxw, int(pil.height * maxw / pil.width)))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=72)
    return base64.b64encode(buf.getvalue()).decode()


def sim(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio() * 100


def collect():
    cases = []
    # Real handheld photos with ground truth (Russian -> Latin translit).
    for p in sorted(glob.glob("/tmp/AngelinaDataset/books/**/*.labeled.jpg", recursive=True))[:6]:
        im = Image.open(p).convert("RGB")
        cases.append({"name": p.split("/")[-1], "img": im, "kind": "real photo (labeled)",
                      "gt": gt_from_csv(p.replace(".jpg", ".csv"), *im.size)})
    # User's real capture (no ground truth).
    import os
    if os.path.exists("/tmp/last_capture.jpg"):
        cases.append({"name": "YOUR real capture", "img": Image.open("/tmp/last_capture.jpg").convert("RGB"),
                      "kind": "your device capture", "gt": None})
    # Synthetic English (known ground truth).
    for path, gt in [("/tmp/sample_en.jpg", "the quick brown fox jumps over the lazy dog"),
                     ("/tmp/sample_multi_en.jpg", "braille vision reads\nthis page out loud\nand answers questions")]:
        if os.path.exists(path):
            cases.append({"name": path.split("/")[-1], "img": Image.open(path).convert("RGB"),
                          "kind": "synthetic english", "gt": gt})
    return cases


def main():
    rows = []
    for c in collect():
        buf = io.BytesIO(); c["img"].save(buf, format="JPEG")
        result = recognizer.recognize(buf.getvalue())
        out = result["text"]
        annot, ndet = annotate(c["img"])
        score = f"{sim(c['gt'], out):.0f}%" if c["gt"] else "—"
        rows.append(f"""
        <tr>
          <td><b>{c['name']}</b><br><span class=k>{c['kind']}</span><br>
              <span class=m>{ndet} cells · {int(result['confidence']*100)}% · rot {result.get('orientation',0)}°</span></td>
          <td><img src="data:image/jpeg;base64,{b64(c['img'])}"></td>
          <td><img src="data:image/jpeg;base64,{b64(annot)}"></td>
          <td><pre>{(c['gt'] or '(no ground truth)')}</pre></td>
          <td><pre>{out or '(nothing)'}</pre></td>
          <td class=score>{score}</td>
        </tr>""")
    html = f"""<!doctype html><html><head><meta charset=utf8><title>Braille Eval</title>
    <style>
    body{{font-family:-apple-system,sans-serif;margin:24px;background:#0b0b0f;color:#eee}}
    h1{{font-weight:700}} table{{border-collapse:collapse;width:100%}}
    td,th{{border:1px solid #333;padding:10px;vertical-align:top;text-align:left}}
    th{{background:#16161d}} img{{max-width:520px;border-radius:8px}}
    pre{{white-space:pre-wrap;font-size:13px;color:#cdd}} .k{{color:#8ab4ff;font-size:12px}}
    .m{{color:#999;font-size:11px}} .score{{font-size:20px;font-weight:700;color:#5fd}}
    </style></head><body>
    <h1>Braille recognition — input · ground truth · model output</h1>
    <p>Pipeline: preprocess (flat-field + CLAHE) → 4-orientation auto-select → YOLOv8 @ imgsz1600 → decode.</p>
    <table><tr><th>case</th><th>input</th><th>model detections</th><th>ground truth</th><th>model output</th><th>similarity</th></tr>
    {''.join(rows)}</table></body></html>"""
    with open("/tmp/braille_eval.html", "w") as f:
        f.write(html)
    print("wrote /tmp/braille_eval.html")


if __name__ == "__main__":
    main()
