"""Fine-tune the ball detector (roboflow/sports football-ball-detection, YOLOv8x @ 1280) on GSR games 4 + 6.

Local smoke test (1 epoch on a small fraction, Mac/mps):
    python train/train_ball.py --epochs 1 --fraction 0.02 --batch 2 --workers 2 --name smoke
Rented GPU:
    python train/train_ball.py --epochs 20 --batch 8

Output: data/runs/ball/<name>/weights/best.pt. The pipeline picks up new weights only when they are
copied to the path in bench.WEIGHTS["ball"] (bench.py's pipeline key hashes the weights). The run used
there: --name gsr46, copied to data/weights/football-ball-detection-gsr46.pt.
"""
import argparse
from pathlib import Path


def device_auto():
    import torch
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ball_yolo/data.yaml")
    ap.add_argument("--weights", default="data/weights/football-ball-detection.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the training images (smoke test)")
    ap.add_argument("--lr0", type=float, default=0.002, help="fine-tuning: lower than the 0.01 of the original run")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default="gsr46")
    a = ap.parse_args()

    # ultralytics resolves 'path: .' in data.yaml against the working directory, not the yaml file;
    # write a copy with the absolute dataset folder so the run works from any directory (Mac or rented GPU)
    src = Path(a.data).resolve()
    run_yaml = src.with_name("data.run.yaml")
    run_yaml.write_text("\n".join(f"path: {src.parent}" if ln.startswith("path:") else ln
                                   for ln in src.read_text().splitlines()) + "\n")

    from ultralytics import YOLO
    model = YOLO(a.weights)
    model.train(
        data=str(run_yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
        workers=a.workers, fraction=a.fraction, device=a.device or device_auto(),
        optimizer="SGD", lr0=a.lr0, lrf=0.1, cos_lr=True, warmup_epochs=1, patience=a.patience,
        mosaic=0.0, close_mosaic=0, fliplr=0.5, scale=0.3, translate=0.1,   # mosaic off as in the original run
        seed=0, deterministic=True, project=str(Path("data/runs/ball").resolve()), name=a.name,
        exist_ok=True, plots=False, amp=True,
    )


if __name__ == "__main__":
    main()
