import os

from ultralytics import YOLO

# Used when no custom model is available (downloaded automatically, ~18 MB)
DEFAULT_MODEL = "yolov5su.pt"


class Detector:
    def __init__(self, model_path="lib/best.pt", conf=0.45, iou=0.45):
        # Use the custom-trained model if a real weights file exists,
        # otherwise fall back to the pretrained COCO model.
        if model_path and os.path.isfile(model_path) and os.path.getsize(model_path) > 0:
            weights = model_path
        else:
            if model_path:
                print(f"[IGNITE] No custom model at {model_path} - using pretrained {DEFAULT_MODEL}")
            weights = DEFAULT_MODEL

        print(f"[IGNITE] Loading YOLO model ({weights})...")
        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou
        print("[IGNITE] Model loaded successfully")

    def predict(self, frame):
        # Ultralytics takes OpenCV's BGR frames directly
        results = self.model(frame, conf=self.conf, iou=self.iou, verbose=False)
        annotated = results[0].plot()  # BGR image with boxes drawn
        return results, annotated
