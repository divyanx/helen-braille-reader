"""
Train a modern detector (YOLO11 or RT-DETR) on the Braille dataset, on a GPU.
After training, exports best.pt -> ONNX + CoreML for deployment.

Usage:
    python train_gpu.py --data /data/braille/data.yaml --model yolo11m \
        --imgsz 1024 --batch 16 --epochs 80 --device 0
"""
import argparse, os
from ultralytics import YOLO, RTDETR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11m")     # yolo11s/m/l/x or rtdetr-l
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--device", default="0")           # "0" GPU, "0,1" multi, "cpu"
    ap.add_argument("--project", default="runs/braille")  # put on Google Drive on Colab
    ap.add_argument("--save_period", type=int, default=10) # also save epoch_N.pt every N
    ap.add_argument("--resume", action="store_true")       # resume from last.pt in project
    args = ap.parse_args()

    Loader = RTDETR if "detr" in args.model else YOLO
    last = f"{args.project}/{args.model}/weights/last.pt"

    if args.resume and os.path.exists(last):
        print("resuming from", last)
        model = Loader(last)
        model.train(resume=True)
    else:
        model = Loader(f"{args.model}.pt")
        model.train(
            data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            device=args.device, project=args.project, name=args.model, exist_ok=True,
            patience=20, optimizer="auto", lr0=0.001, warmup_epochs=3,
            save=True, save_period=args.save_period,   # checkpoints -> Drive
            mosaic=0.6, close_mosaic=10, degrees=5, perspective=0.0004, scale=0.4,
            translate=0.1, shear=2, fliplr=0.0, flipud=0.0,
            hsv_h=0.0, hsv_s=0.3, hsv_v=0.4, cache=False, workers=8, verbose=True,
        )
    best = f"{args.project}/{args.model}/weights/best.pt"
    print("best weights:", best)
    # Export for deployment (backend can load .pt directly; ONNX/CoreML for edge).
    try:
        YOLO(best).export(format="onnx", imgsz=args.imgsz, simplify=True)
        YOLO(best).export(format="coreml", imgsz=args.imgsz, nms=True)
    except Exception as e:
        print("export note:", e)
    print("DONE. Validate with: yolo val model=%s data=%s" % (best, args.data))


if __name__ == "__main__":
    main()
