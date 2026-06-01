#!/bin/bash
# One-shot: generate synthetic + merge real data + train YOLO11 on GPU.
# Usage: ./run_all.sh [OUT_DIR] [NUM_SYNTHETIC] [MODEL] [IMGSZ] [BATCH] [EPOCHS]
set -e
OUT=${1:-/data/braille}
N=${2:-8000}
MODEL=${3:-yolo11m}
IMGSZ=${4:-1024}
BATCH=${5:-16}
EPOCHS=${6:-80}

echo ">> 1/3  Generating $N synthetic images -> $OUT"
python gen_synthetic.py --out "$OUT" --n "$N"

echo ">> 2/3  Downloading + merging real datasets (Angelina, DSBI)"
python prep_real.py --out "$OUT" || echo "(real data optional; continuing)"

echo ">> 3/3  Training $MODEL on GPU"
python train_gpu.py --data "$OUT/data.yaml" --model "$MODEL" \
    --imgsz "$IMGSZ" --batch "$BATCH" --epochs "$EPOCHS" --device 0

echo ">> Done. Best weights under runs/braille/$MODEL/weights/best.pt"
echo ">> Drop best.pt into the backend and point recognizer.HF_FILE at it (same 64-class decoder)."
