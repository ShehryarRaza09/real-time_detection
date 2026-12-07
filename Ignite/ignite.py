import argparse
import os
import sys
import threading
import time

import cv2

# Allow running from any folder: python Ignite/ignite.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from core.capture import ScreenCapture, CameraError
from core.detector import Detector, DEFAULT_MODEL, FAST_MODEL

WINDOW = "Ignite - Detection View"


class DetectionWorker:
    """Runs the detector on a background thread on the newest camera frame.

    The display loop shows every camera frame at full speed and draws the most
    recent detection on top, so the video stays smooth even if the model only
    manages a few detections per second on a slow CPU.
    """

    def __init__(self, detector, capture):
        self.detector = detector
        self.capture = capture
        self.result = None
        self.fps = 0.0
        self.error = None
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        last_id = None
        while self._running:
            try:
                frame, frame_id = self.capture.get_frame(last_id)
            except CameraError:
                return  # the display loop reports camera errors
            if frame is None:
                time.sleep(0.005)
                continue
            last_id = frame_id
            start = time.time()
            try:
                self.result = self.detector.detect(frame)
            except Exception as e:  # keep the video running, report once
                self.error = e
                return
            dt = time.time() - start
            self.fps = 0.8 * self.fps + 0.2 * (1.0 / max(dt, 1e-5)) if self.fps else 1.0 / max(dt, 1e-5)

    def stop(self):
        self._running = False
        self._thread.join(timeout=2.0)


def parse_args():
    p = argparse.ArgumentParser(description="Ignite real-time object detection")
    p.add_argument("--model", default=os.path.join(BASE_DIR, "lib", "best.pt"),
                   help="Custom weights (used if the file exists and is not empty)")
    p.add_argument("--fallback", default=DEFAULT_MODEL,
                   help="Pretrained model used when there is no custom model, "
                        f"default {DEFAULT_MODEL} (~4,500 kinds of objects); "
                        f"{FAST_MODEL} is faster but knows only 80")
    p.add_argument("--fast", action="store_true",
                   help=f"Shortcut for --fallback {FAST_MODEL} (80 common objects, fastest)")
    p.add_argument("--all-objects", action="store_true",
                   help="Show every detected object, not only the ones held in a hand")
    p.add_argument("--no-body-box", action="store_true",
                   help="Use the object model's person box (includes arms) instead of the "
                        "pose-based head-and-body box")
    p.add_argument("--imgsz", type=int, default=416,
                   help="Detection input size: 320 = fastest, 640 = most accurate")
    p.add_argument("--conf", type=float, default=0.35, help="Minimum confidence (0-1)")
    p.add_argument("--camera", type=int, default=0, help="Camera index")
    return p.parse_args()


def main():
    args = parse_args()
    print("[IGNITE] Starting real-time detection system...")

    try:
        capture = ScreenCapture(camera_index=args.camera)
    except CameraError as e:
        sys.exit(f"[IGNITE] ERROR: {e}")

    try:
        detector = Detector(model_path=args.model, conf=args.conf, imgsz=args.imgsz,
                            fallback=FAST_MODEL if args.fast else args.fallback,
                            body_boxes=not args.no_body_box,
                            held_only=not args.all_objects)
    except Exception:
        capture.release()
        raise

    worker = DetectionWorker(detector, capture)
    print("[IGNITE] Press 'q' in the window to quit")

    # Resizable window that keeps the camera's aspect ratio
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, 1280, 720)

    video_fps = 0.0
    last_id = None
    try:
        while True:
            try:
                frame, last_id = capture.get_frame(last_id)
            except CameraError as e:
                print(f"[IGNITE] ERROR: {e}")
                break
            if worker.error is not None:
                print(f"[IGNITE] Detection error: {worker.error}")
                break

            if frame is None:
                if cv2.waitKey(5) & 0xFF == ord('q'):
                    break
                continue

            result = worker.result
            annotated = Detector.draw(result, frame)

            now = time.time()
            inst = 1.0 / max(now - capture.last_time, 1e-5)
            video_fps = 0.9 * video_fps + 0.1 * inst if video_fps else inst
            capture.last_time = now

            count = 0 if result is None else len(result)
            status = f"Video {video_fps:4.1f} FPS | Detection {worker.fps:4.1f} FPS | Objects: {count}"
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 30), (0, 0, 0), -1)
            cv2.putText(annotated, status, (8, 21),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow(WINDOW, annotated)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed with the X button
    finally:
        worker.stop()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
