"""Fine-tune YOLO on your own dataset and save the result as lib/best.pt.

Usage (from the Ignite folder):
    python train/train.py --data path/to/data.yaml --epochs 50
"""
import argparse
import os
import shutil

from ultralytics import YOLO

IGNITE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def train(data_path, epochs=50, imgsz=640, base_model="yolov5su.pt"):
    print("[IGNITE] Starting training...")

    model = YOLO(base_model)
    model.train(data=data_path, epochs=epochs, imgsz=imgsz)

    best = os.path.join(str(model.trainer.save_dir), "weights", "best.pt")
    target = os.path.join(IGNITE_DIR, "lib", "best.pt")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copy(best, target)
    print(f"[IGNITE] Best weights copied to {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a custom Ignite detector")
    parser.add_argument("--data", default="data.yaml", help="YOLO dataset YAML")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--model", default="yolov5su.pt", help="Base weights to fine-tune")
    args = parser.parse_args()
    train(args.data, args.epochs, args.imgsz, args.model)
