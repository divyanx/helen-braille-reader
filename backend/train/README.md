# Helen — Braille model training (synthetic + real → YOLO11)

Self-contained pipeline to train a Braille **cell detector** that's robust to
angle / lighting / clutter, using a realistic synthetic generator + real data.
Outputs a `best.pt` that drops into the backend with **zero code changes**
(same 64-class convention as the current decoder).

## On your GPU node

```bash
pip install -r requirements.txt          # torch+CUDA assumed preinstalled
chmod +x run_all.sh
./run_all.sh /data/braille 8000 yolo11m 1024 16 80
#            ^out          ^synthetic ^model ^imgsz ^batch ^epochs
```

That runs three steps:
1. **`gen_synthetic.py`** — N realistic synthetic images (embossed/printed dots,
   random perspective = all angles, directional lighting + vignette, paper
   textures, **surrounding printed-text/line/box distractors**, blur/noise/JPEG),
   with correct YOLO labels transformed through the warp.
2. **`prep_real.py`** — clones + converts **Angelina** (real photos) and **DSBI**
   (scans) and merges them into the same dataset.
3. **`train_gpu.py`** — trains YOLO11m on GPU, exports `best.pt` → ONNX + CoreML.

~8k synthetic + ~400 real on one modern GPU ≈ **45–75 min** for 80 epochs.

## Verify before the long run (10 s)
```bash
python gen_synthetic.py --out /tmp/check --n 30
python verify.py /tmp/check        # writes /tmp/check_vis.jpg with boxes drawn
```
Open the image — red boxes must sit on the braille cells.

## Try variants
- Bigger/stronger: `./run_all.sh /data/braille 12000 yolo11l 1024 12 100`
- Transformer (no NMS, strong on small objects): `--model rtdetr-l` (edit run_all.sh)
- More synthetic = more diversity. Push `N` to 15–20k if time allows.

## Deploy the trained model (one env var)
Copy `runs/braille/yolo11m/weights/best.pt` to the backend, then:
```bash
export BRAILLE_WEIGHTS=/path/to/best.pt
# restart uvicorn — recognizer loads it instead of snoop2head. Decoder unchanged.
```

## Notes
- Classes = `int("d1d2d3d4d5d6", 2)` (0–63). The decoder (`recognizer.py`) and the
  app are unchanged — only the detector improves.
- No vertical/horizontal flips (braille is orientation-specific); perspective +
  lighting + clutter augmentation are the levers that fix the real-world failures.
- If `torch` isn't CUDA-enabled on the node:
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`
