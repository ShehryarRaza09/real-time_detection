import cv2
import time


class CameraError(RuntimeError):
    pass


class ScreenCapture:
    """Reads frames from a webcam (despite the historical name)."""

    def __init__(self, camera_index=0, region_size=416):
        self.cap = cv2.VideoCapture(camera_index)  # 0 = default / front camera
        self.last_time = time.time()
        self.failures = 0

        if not self.cap.isOpened():
            raise CameraError(f"Camera {camera_index} not found")

    def get_frame(self):
        ret, frame = self.cap.read()

        if not ret:
            self.failures += 1
            if self.failures > 50:
                raise CameraError("Camera stopped delivering frames")
            time.sleep(0.02)
            return None

        self.failures = 0
        return frame

    def release(self):
        self.cap.release()
