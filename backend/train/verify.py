"""Draw YOLO labels on a few generated images to sanity-check alignment.
Usage: python verify.py /tmp/check  -> writes /tmp/check_vis.jpg"""
import glob, sys, cv2

root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/check"
imgs = sorted(glob.glob(f"{root}/images/train/*.jpg"))[:6]
tiles = []
for p in imgs:
    im = cv2.imread(p); H, W = im.shape[:2]
    lbl = p.replace("images", "labels").replace(".jpg", ".txt")
    try:
        for line in open(lbl):
            _, xc, yc, w, h = line.split()
            xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
            cv2.rectangle(im, (int(xc - w / 2), int(yc - h / 2)),
                          (int(xc + w / 2), int(yc + h / 2)), (0, 0, 255), 2)
    except FileNotFoundError:
        pass
    tiles.append(cv2.resize(im, (520, int(520 * H / W))))
if tiles:
    hmax = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    grid = cv2.vconcat([cv2.hconcat(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(f"{root}_vis.jpg", grid)
    print("wrote", f"{root}_vis.jpg")
