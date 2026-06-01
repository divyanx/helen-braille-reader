"""Fine-tune a modern detector on the unified Braille dataset (MPS).
Usage: python train/train.py yolo11m   (or rtdetr-l)"""
import sys
from ultralytics import YOLO, RTDETR

model_name = sys.argv[1] if len(sys.argv) > 1 else "yolo11m"
imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
Loader = RTDETR if "detr" in model_name else YOLO
model = Loader(f"{model_name}.pt")
model.train(
    data="/tmp/braille_yolo/data.yaml",
    epochs=100, imgsz=imgsz, batch=4, device="mps",
    project="/tmp/braille_train", name=model_name,
    patience=25, optimizer="AdamW", lr0=0.001,
    degrees=3, translate=0.05, scale=0.3, fliplr=0.0, mosaic=0.5,
    hsv_v=0.3, hsv_s=0.2, exist_ok=True, verbose=True,
)
print("DONE", model_name)
