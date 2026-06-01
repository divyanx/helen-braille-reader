"""
Download + convert real Braille datasets (Angelina photos, DSBI scans) into YOLO
format and ADD them to an existing dataset dir (e.g. the synthetic output), so
the model trains on synthetic + real together.

Usage:
    python prep_real.py --out /data/braille    # same --out you gave gen_synthetic
Requires: git, PIL. Clones the datasets if not already present under /tmp.
"""
import argparse, glob, os, random, shutil, subprocess
from PIL import Image

random.seed(1)


def clone(url, path):
    if not os.path.isdir(path):
        subprocess.run(["git", "clone", "--depth", "1", url, path], check=False)


def mask_to_cls(mask):
    return int("".join("1" if (mask >> i) & 1 else "0" for i in range(6)), 2)


def dots_to_cls(d):
    return int("".join(str(int(x)) for x in d), 2)


def collect_angelina():
    out = []
    for csv in glob.glob("/tmp/AngelinaDataset/**/*.labeled.csv", recursive=True):
        img = csv.replace(".csv", ".jpg")
        if not os.path.exists(img):
            continue
        boxes = []
        for line in open(csv):
            p = line.strip().split(";")
            if len(p) < 5:
                continue
            l, t, r, b = map(float, p[:4])
            boxes.append((mask_to_cls(int(p[4])), (l + r) / 2, (t + b) / 2, abs(r - l), abs(b - t)))
        if boxes:
            out.append((img, boxes))
    return out


def collect_dsbi():
    out = []
    for txt in glob.glob("/tmp/DSBI/data/**/*+recto.txt", recursive=True):
        img = txt.replace(".txt", ".jpg")
        if not os.path.exists(img):
            continue
        lines = [l.strip() for l in open(txt) if l.strip()]
        if len(lines) < 4:
            continue
        try:
            vl = list(map(int, lines[1].split())); hl = list(map(int, lines[2].split()))
            W, H = Image.open(img).size
            boxes = []
            for cell in lines[3:]:
                pr = cell.split()
                if len(pr) < 8:
                    continue
                row, col = int(pr[0]), int(pr[1]); dots = list(map(int, pr[2:8]))
                li, ri, ti, bi = 2 * (col - 1), 2 * col - 1, 3 * (row - 1), 3 * row - 1
                if ri >= len(vl) or bi >= len(hl):
                    continue
                x0, x1, y0, y1 = vl[li], vl[ri], hl[ti], hl[bi]
                pad = (x1 - x0) * 0.25
                boxes.append((dots_to_cls(dots), (x0 + x1) / 2 / W, (y0 + y1) / 2 / H,
                              (x1 - x0 + 2 * pad) / W, (y1 - y0 + 2 * pad) / H))
            if boxes:
                out.append((img, boxes))
        except Exception:
            continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/braille_synth")
    ap.add_argument("--val_frac", type=float, default=0.1)
    args = ap.parse_args()

    clone("https://github.com/IlyaOvodov/AngelinaDataset.git", "/tmp/AngelinaDataset")
    clone("https://github.com/yeluo1994/DSBI.git", "/tmp/DSBI")

    samples = collect_angelina() + collect_dsbi()
    random.shuffle(samples)
    print(f"real samples: {len(samples)}")
    nval = int(len(samples) * args.val_frac)
    for s in ["images/train", "images/val", "labels/train", "labels/val"]:
        os.makedirs(f"{args.out}/{s}", exist_ok=True)
    for i, (img, boxes) in enumerate(samples):
        split = "val" if i < nval else "train"
        stem = f"real_{i:05d}"
        shutil.copy(img, f"{args.out}/images/{split}/{stem}.jpg")
        with open(f"{args.out}/labels/{split}/{stem}.txt", "w") as f:
            for cls, xc, yc, w, h in boxes:
                f.write(f"{cls} {xc:.6f} {yc:.6f} {abs(w):.6f} {abs(h):.6f}\n")
    print("merged real data into", args.out)


if __name__ == "__main__":
    main()
