"""
Realistic synthetic Braille dataset generator for YOLO detection.

Content modes: single CHARACTERS, short phrases, long SENTENCES, dense FULL PAGES.
Scenes: page fills frame OR page placed on a textured SURFACE (wood desk / table /
coloured) with margins, drop shadow, rotation & partial views — plus surrounding
printed-text/line/box distractors.
Rendering: photometric EMBOSSED dots (hemisphere normals × random light) or
printed; random perspective (all angles), lighting, paper texture, blur, noise.
Labels: YOLO format, 64 classes = int("d1d2d3d4d5d6", 2)  (matches the decoder).

Usage: python gen_synthetic.py --out /data/braille --n 12000
"""
import argparse, math, os, random
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

LETTER_DOTS = {'a':{1},'b':{1,2},'c':{1,4},'d':{1,4,5},'e':{1,5},'f':{1,2,4},
'g':{1,2,4,5},'h':{1,2,5},'i':{2,4},'j':{2,4,5},'k':{1,3},'l':{1,2,3},'m':{1,3,4},
'n':{1,3,4,5},'o':{1,3,5},'p':{1,2,3,4},'q':{1,2,3,4,5},'r':{1,2,3,5},'s':{2,3,4},
't':{2,3,4,5},'u':{1,3,6},'v':{1,2,3,6},'w':{2,4,5,6},'x':{1,3,4,6},'y':{1,3,4,5,6},
'z':{1,3,5,6}}
DP = {1:(0,0),2:(0,1),3:(0,2),4:(1,0),5:(1,1),6:(1,2)}
CORPUS = ("the quick brown fox jumps over the lazy dog every good boy does fine "
          "knowledge is power read with confidence open the door welcome home braille "
          "opens worlds light travels fast water flows downhill mountains stand tall the "
          "sun rises in the east children love to learn music fills the air time heals "
          "all wounds practice makes perfect a journey of a thousand miles begins with a "
          "single step honesty is the best policy actions speak louder than words").split()
LETTERS = list("abcdefghijklmnopqrstuvwxyz")


def dots_to_cls(dots):
    return int("".join("1" if i in dots else "0" for i in range(1, 7)), 2)


def find_font(size):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
              "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"]:
        if os.path.exists(p):
            try: return ImageFont.truetype(p, size)
            except Exception: pass
    return ImageFont.load_default()


def emboss_sprite(R, light, strength):
    n = 2 * R
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float32)
    x = (xs - R) / R; y = (ys - R) / R
    rr = x * x + y * y; mask = rr <= 1.0
    z = np.sqrt(np.clip(1 - rr, 0, 1))
    shade = np.clip(x * light[0] + y * light[1] + z * light[2], 0, None)
    delta = (shade - 0.55) * strength
    delta[~mask] = 0
    return delta


def pick_content(rng):
    mode = rng.choices(["chars", "short", "sentence", "page"], weights=[0.18, 0.25, 0.35, 0.22])[0]
    if mode == "chars":
        return ["".join(rng.choice(LETTERS) for _ in range(rng.randint(1, 5)))]
    if mode == "short":
        return [" ".join(rng.choice(CORPUS) for _ in range(rng.randint(2, 4)))
                for _ in range(rng.randint(1, 2))]
    if mode == "page":
        return [" ".join(rng.choice(CORPUS) for _ in range(rng.randint(6, 12)))
                for _ in range(rng.randint(7, 14))]
    return [" ".join(rng.choice(CORPUS) for _ in range(rng.randint(4, 8)))
            for _ in range(rng.randint(2, 5))]


def make_surface(w, h, rng):
    """Textured background: wood desk / dark table / coloured / marble."""
    kind = rng.choice(["wood", "wood", "desk", "colored", "marble"])
    if kind == "wood":
        base = np.array([rng.randint(90, 150), rng.randint(60, 100), rng.randint(30, 60)], np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grain = np.sin(xx / rng.uniform(6, 16) + np.sin(yy / 40.0) * 2) * 14
        img = base[None, None, :] + grain[..., None]
    elif kind == "desk":
        v = rng.randint(30, 90)
        img = np.ones((h, w, 3), np.float32) * v
    elif kind == "marble":
        n = cv2.GaussianBlur(np.random.randn(h, w).astype(np.float32), (0, 0), 9) * 40
        base = np.array([rng.randint(150, 210)] * 3, np.float32)
        img = base[None, None, :] + n[..., None]
    else:
        base = np.array([rng.randint(40, 180) for _ in range(3)], np.float32)
        img = np.ones((h, w, 3), np.float32) * base[None, None, :]
    img += np.random.randn(h, w, 1) * rng.uniform(2, 7)
    return np.clip(img, 0, 255).astype(np.uint8)


def render_page(rng):
    embossed = rng.random() < 0.7
    r = rng.randint(5, 11); gap = int(r * rng.uniform(2.0, 2.7))
    pitch = int(gap * rng.uniform(2.5, 3.0)); wgap = int(pitch * rng.uniform(1.6, 2.0))
    line_h = 3 * gap + rng.randint(int(gap * 1.2), int(gap * 2.4))
    margin = rng.randint(40, 110)
    lines = pick_content(rng)

    maxw = 0
    for ln in lines:
        w = margin
        for ch in ln:
            w += wgap if ch == " " else pitch
        maxw = max(maxw, w + margin)
    W = max(maxw, 320); H = margin * 2 + line_h * len(lines)

    base = rng.randint(205, 252)
    bg = np.clip(base + np.array([rng.randint(-8, 12), rng.randint(-6, 10), rng.randint(-10, 6)]), 0, 255).astype(np.uint8)
    img = (np.ones((H, W, 3), np.uint8) * bg).astype(np.int16)
    img += (np.random.randn(H, W, 1) * rng.uniform(1.5, 6)).astype(np.int16)
    img = np.clip(img, 0, 255).astype(np.uint8)

    pil = Image.fromarray(img); draw = ImageDraw.Draw(pil)
    if rng.random() < 0.6:
        font = find_font(rng.randint(14, 30))
        for _ in range(rng.randint(1, 5)):
            draw.text((rng.randint(0, max(1, W - 200)), rng.randint(0, max(1, H - 30))),
                      " ".join(rng.choice(CORPUS) for _ in range(rng.randint(1, 4)))[:24],
                      fill=(rng.randint(60, 150),) * 3, font=font)
    if rng.random() < 0.35:
        for _ in range(rng.randint(1, 3)):
            x0, y0 = rng.randint(0, W), rng.randint(0, H)
            draw.rectangle([x0, y0, x0 + rng.randint(40, 250), y0 + rng.randint(20, 120)],
                           outline=(rng.randint(80, 160),) * 3, width=rng.randint(1, 3))
    img = np.array(pil).astype(np.int16)

    cells = []; fg = rng.randint(15, 70)
    light = np.array([rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7), rng.uniform(0.5, 1.0)])
    light /= (np.linalg.norm(light) + 1e-6)
    strength = rng.uniform(45, 95)
    # Dot radius + light are constant per image -> compute the embossed sprite ONCE.
    sprite = emboss_sprite(r, light, strength)[..., None].astype(np.int16) if embossed else None
    for li, ln in enumerate(lines):
        x = margin; ytop = margin + li * line_h
        for ch in ln:
            if ch == " ": x += wgap; continue
            dots = LETTER_DOTS.get(ch.lower(), set())
            for dot in dots:
                c, rr = DP[dot]; cx = x + c * gap; cy = ytop + rr * gap
                if embossed:
                    y0s, x0s = int(cy - r), int(cx - r); y1s, x1s = y0s + 2 * r, x0s + 2 * r
                    if 0 <= x0s and x1s <= W and 0 <= y0s and y1s <= H:
                        img[y0s:y1s, x0s:x1s, :] += sprite
                else:
                    cv2.circle(img, (int(cx), int(cy)), r, (fg, fg, fg), -1, cv2.LINE_AA)
            cells.append((dots_to_cls(dots), x - r, ytop - r, x + gap + r, ytop + 2 * gap + r))
            x += pitch
    return np.clip(img, 0, 255).astype(np.uint8), cells


def compose(page, cells, rng):
    ph, pw = page.shape[:2]
    on_surface = rng.random() < 0.55
    if on_surface:
        scale = rng.uniform(0.55, 0.92)
        sw = int(pw / rng.uniform(0.45, 0.85)); sh = int(ph / rng.uniform(0.4, 0.85))
        sw = max(sw, pw + 60); sh = max(sh, ph + 60)
        surface = make_surface(sw, sh, rng)
        tw, th = pw * scale, ph * scale
        ox = rng.uniform(-tw * 0.1, sw - tw * 0.9)   # allow partial view (page edge off-frame)
        oy = rng.uniform(-th * 0.1, sh - th * 0.9)
        ang = math.radians(rng.uniform(-12, 12))
        ca, sa = math.cos(ang), math.sin(ang)
        def tf(px, py):
            x = px * scale; y = py * scale
            return (ox + x * ca - y * sa, oy + x * sa + y * ca)
        dst = np.float32([tf(0, 0), tf(pw, 0), tf(pw, ph), tf(0, ph)])
    else:
        sw, sh = pw, ph
        surface = None
        m = rng.uniform(0.0, 0.16)
        dst = np.float32([[sw * rng.uniform(0, m), sh * rng.uniform(0, m)],
                          [sw * (1 - rng.uniform(0, m)), sh * rng.uniform(0, m)],
                          [sw * (1 - rng.uniform(0, m)), sh * (1 - rng.uniform(0, m))],
                          [sw * rng.uniform(0, m), sh * (1 - rng.uniform(0, m))]])
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    M = cv2.getPerspectiveTransform(src, dst)
    mask = cv2.warpPerspective(np.ones((ph, pw), np.uint8) * 255, M, (sw, sh))
    warped = cv2.warpPerspective(page, M, (sw, sh))
    if surface is None:
        scene = warped
        # fill any border with page bg
        scene[mask == 0] = page[0, 0]
    else:
        scene = surface.copy().astype(np.float32)
        # drop shadow
        Msh = M.copy()
        sh_mask = cv2.warpPerspective(np.ones((ph, pw), np.uint8) * 255,
                                      np.array([[1, 0, 8], [0, 1, 10], [0, 0, 1]], np.float32) @ M,
                                      (sw, sh))
        sh_mask = cv2.GaussianBlur(sh_mask, (0, 0), 9).astype(np.float32) / 255.0
        scene *= (1 - 0.35 * sh_mask[..., None])
        m3 = (mask.astype(np.float32) / 255.0)[..., None]
        scene = scene * (1 - m3) + warped.astype(np.float32) * m3
        scene = scene.astype(np.uint8)

    new_cells = []
    for cls, x0, y0, x1, y1 in cells:
        pts = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
        w = cv2.perspectiveTransform(pts, M).reshape(-1, 2)
        new_cells.append((cls, w[:, 0].min(), w[:, 1].min(), w[:, 0].max(), w[:, 1].max()))
    return scene, new_cells


def degrade(img, rng):
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    grad = 1.0 + (rng.uniform(-1, 1) * (xx / W - 0.5) + rng.uniform(-1, 1) * (yy / H - 0.5)) * rng.uniform(0.1, 0.5)
    vig = 1.0 - rng.uniform(0, 0.35) * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2)
    img = np.clip(img.astype(np.float32) * (grad * vig)[..., None], 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (rng.choice([3, 3, 5]),) * 2, 0)
    if rng.random() < 0.6:
        img = np.clip(img.astype(np.int16) + (np.random.randn(H, W, 3) * rng.uniform(2, 9)).astype(np.int16), 0, 255).astype(np.uint8)
    return img


def gen_one(rng):
    page, cells = render_page(rng)
    # Cap page size BEFORE the expensive warp/surface/noise ops (big full pages
    # were the bottleneck). Labels are normalized later, so a resize is free.
    ph, pw = page.shape[:2]; maxd = 1200
    if max(ph, pw) > maxd:
        s = maxd / max(ph, pw)
        page = cv2.resize(page, (max(1, int(pw * s)), max(1, int(ph * s))), interpolation=cv2.INTER_AREA)
        cells = [(c, x0 * s, y0 * s, x1 * s, y1 * s) for c, x0, y0, x1, y1 in cells]
    scene, cells = compose(page, cells, rng)
    scene = degrade(scene, rng)
    H, W = scene.shape[:2]
    labels = []
    for cls, x0, y0, x1, y1 in cells:
        x0 = max(0, min(W, x0)); x1 = max(0, min(W, x1))
        y0 = max(0, min(H, y0)); y1 = max(0, min(H, y1))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        labels.append((cls, (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H))
    return scene, labels


_OUT = None; _NVAL = None; _SEED = None


def _worker(i):
    # Deterministic per-image RNG so the dataset reproduces exactly on resume.
    s = (_SEED * 1_000_003 + i * 7919) & 0x7FFFFFFF
    rng = random.Random(s); np.random.seed(s)
    img, labels = gen_one(rng)
    if not labels:
        return 0
    split = "val" if i < _NVAL else "train"
    stem = f"syn_{i:06d}"
    cv2.imwrite(f"{_OUT}/images/{split}/{stem}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(70, 95)])
    with open(f"{_OUT}/labels/{split}/{stem}.txt", "w") as f:
        for cls, xc, yc, w, h in labels:
            f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
    return 1


def _init(out, nval, seed):
    global _OUT, _NVAL, _SEED
    _OUT, _NVAL, _SEED = out, nval, seed
    cv2.setNumThreads(1)   # let the Pool parallelize across cores, not within


def main():
    from multiprocessing import Pool, cpu_count
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/braille_synth")
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--val_frac", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)   # 0 = all CPUs
    args = ap.parse_args()
    for s in ["images/train", "images/val", "labels/train", "labels/val"]:
        os.makedirs(f"{args.out}/{s}", exist_ok=True)
    nval = int(args.n * args.val_frac)
    nw = args.workers or cpu_count()
    print(f"generating {args.n} images on {nw} workers...")
    done = 0
    with Pool(nw, initializer=_init, initargs=(args.out, nval, args.seed)) as p:
        for k, r in enumerate(p.imap_unordered(_worker, range(args.n), chunksize=16)):
            done += r
            if (k + 1) % 1000 == 0:
                print(f"  {k+1}/{args.n}")
    with open(f"{args.out}/data.yaml", "w") as f:
        f.write(f"path: {args.out}\ntrain: images/train\nval: images/val\nnc: 64\nnames:\n")
        for i in range(64):
            f.write(f"  {i}: '{format(i, '06b')}'\n")
    print(f"done -> {args.out}  ({done} images written)")


if __name__ == "__main__":
    main()
