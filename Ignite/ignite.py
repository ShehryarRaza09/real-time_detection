import os
import sys
import time

import cv2

# Allow running from any folder: python Ignite/ignite.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from core.capture import ScreenCapture, CameraError
from core.detector import Detector

WINDOW = "Ignite - Detection View"


def main():
    print("[IGNITE] Starting real-time detection system...")

    try:
        capture = ScreenCapture(camera_index=0)
    except CameraError as e:
        sys.exit(f"[IGNITE] ERROR: {e}")

    detector = Detector(model_path=os.path.join(BASE_DIR, "lib", "best.pt"))
    print("[IGNITE] Press 'q' in the window to quit")

    try:
        while True:
            try:
                frame = capture.get_frame()
            except CameraError as e:
                print(f"[IGNITE] ERROR: {e}")
                break

            if frame is None:
                continue

            results, annotated_frame = detector.predict(frame)

            # FPS calculation (safe)
            now = time.time()
            fps = int(1 / max(now - capture.last_time, 1e-5))
            capture.last_time = now

            cv2.putText(annotated_frame, f"FPS: {fps}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(WINDOW, annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
