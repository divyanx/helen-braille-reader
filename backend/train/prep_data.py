"""
Build a unified YOLO-format Braille detection dataset from:
  - Angelina (real smartphone photos, CSV bitmask labels)
  - DSBI (scanned double-sided pages, grid-line + per-cell labels)
  - synthetic English (generated, varied)
Classes = 64 six-dot patterns (class index = int("d1d2d3d4d5d6", 2)), matching
the snoop2head convention so the existing decoder still applies.
Output: /tmp/braille_yolo/{images,labels}/{train,val} + data.yaml
"""
import glob, os, random, shutil
from PIL import Image, ImageDraw

random.seed(0)
OUT = "/tmp/braille_yolo"
for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)

samples = []  # (image_path_or_PILsaver, list[(cls, xc,yc,w,h)])


def mask_to_cls(mask: int) -> int:
    s = "".join("1" if (mask >> i) & 1 else "0" for i in range(6))
    return int(s, 2)


def dots_to_cls(d):  # d = 6 ints in dot order d1..d6
    return int("".join(str(int(x)) for x in d), 2)


# ---- Angelina (CSV: l;t;r;b;maskbit, normalized) ----
ang = 0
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
        boxes.append((mask_to_cls(int(p[4])), (l + r) / 2, (t + b) / 2, r - l, b - t))
    if boxes:
        samples.append((img, boxes)); ang += 1

# ---- DSBI (grid lines + per-cell dots) ----
dsbi = 0
for txt in glob.glob("/tmp/DSBI/data/**/*+recto.txt", recursive=True):
    img = txt.replace(".txt", ".jpg")
    if not os.path.exists(img):
        continue
    lines = [l.strip() for l in open(txt) if l.strip()]
    if len(lines) < 4:
        continue
    try:
        vl = list(map(int, lines[1].split()))
        hl = list(map(int, lines[2].split()))
        W, H = Image.open(img).size
        boxes = []
        for cell in lines[3:]:
            parts = cell.split()
            if len(parts) < 8:
                continue
            row, col = int(parts[0]), int(parts[1])
            dots = list(map(int, parts[2:8]))
            li, ri = 2 * (col - 1), 2 * col - 1
            ti, bi = 3 * (row - 1), 3 * row - 1
            if ri >= len(vl) or bi >= len(hl):
                continue
            x0, x1 = vl[li], vl[ri]; y0, y1 = hl[ti], hl[bi]
            pad = (x1 - x0) * 0.25
            xc = (x0 + x1) / 2 / W; yc = (y0 + y1) / 2 / H
            w = (x1 - x0 + 2 * pad) / W; h = (y1 - y0 + 2 * pad) / H
            boxes.append((dots_to_cls(dots), xc, yc, w, h))
        if boxes:
            samples.append((img, boxes)); dsbi += 1
    except Exception:
        continue

# ---- Synthetic English (varied geometry/contrast/rotation) ----
LD = {'a':{1},'b':{1,2},'c':{1,4},'d':{1,4,5},'e':{1,5},'f':{1,2,4},'g':{1,2,4,5},
'h':{1,2,5},'i':{2,4},'j':{2,4,5},'k':{1,3},'l':{1,2,3},'m':{1,3,4},'n':{1,3,4,5},
'o':{1,3,5},'p':{1,2,3,4},'q':{1,2,3,4,5},'r':{1,2,3,5},'s':{2,3,4},'t':{2,3,4,5},
'u':{1,3,6},'v':{1,2,3,6},'w':{2,4,5,6},'x':{1,3,4,6},'y':{1,3,4,5,6},'z':{1,3,5,6}}
DP = {1:(0,0),2:(0,1),3:(0,2),4:(1,0),5:(1,1),6:(1,2)}
WORDS = ["hello world","the quick brown fox","braille is power","read with helen",
         "open the door","good morning","welcome home","thank you very much",
         "i can read now","knowledge is freedom","every page matters","light and shadow"]
syn_dir = f"{OUT}/_syn"; os.makedirs(syn_dir, exist_ok=True)
syn = 0
for n in range(120):
    text = random.choice(WORDS)
    r = random.randint(7, 12); gap = int(r * random.uniform(2.0, 2.6))
    pitch = int(gap * random.uniform(2.6, 3.0)); wgap = int(pitch * 1.8)
    margin = 60; bg = random.randint(225, 255); fg = random.randint(10, 70)
    x = margin; cells = []
    for ch in text:
        if ch == ' ': x += wgap; continue
        cells.append((ch, x)); x += pitch
    Wd = x + margin; Hd = margin * 2 + 2 * gap + 2 * r
    img = Image.new('RGB', (Wd, Hd), (bg, bg, bg)); d = ImageDraw.Draw(img)
    boxes = []
    for ch, x0 in cells:
        dots = LD[ch]
        for dot in dots:
            c, rr = DP[dot]; cx = x0 + c * gap; cy = margin + rr * gap
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(fg, fg, fg))
        cls = dots_to_cls([1 if i in dots else 0 for i in range(1, 7)])
        bx0 = x0 - r; bx1 = x0 + gap + r; by0 = margin - r; by1 = margin + 2 * gap + r
        boxes.append((cls, (bx0 + bx1) / 2 / Wd, (by0 + by1) / 2 / Hd,
                      (bx1 - bx0) / Wd, (by1 - by0) / Hd))
    p = f"{syn_dir}/syn_{n}.jpg"; img.save(p, quality=90)
    samples.append((p, boxes)); syn += 1

print(f"Angelina:{ang}  DSBI:{dsbi}  synthetic:{syn}  total:{len(samples)}")

# ---- split + write ----
random.shuffle(samples)
nval = max(1, int(len(samples) * 0.12))
for i, (img, boxes) in enumerate(samples):
    split = "val" if i < nval else "train"
    stem = f"{i:05d}"
    shutil.copy(img, f"{OUT}/images/{split}/{stem}.jpg")
    with open(f"{OUT}/labels/{split}/{stem}.txt", "w") as f:
        for cls, xc, yc, w, h in boxes:
            f.write(f"{cls} {xc:.6f} {yc:.6f} {abs(w):.6f} {abs(h):.6f}\n")

names = {i: format(i, "06b") for i in range(64)}
with open(f"{OUT}/data.yaml", "w") as f:
    f.write(f"path: {OUT}\ntrain: images/train\nval: images/val\nnc: 64\n")
    f.write("names:\n")
    for i in range(64):
        f.write(f"  {i}: '{names[i]}'\n")
print("wrote", OUT, "/data.yaml")
