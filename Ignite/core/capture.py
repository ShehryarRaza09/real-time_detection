import threading
import time

import cv2


class CameraError(RuntimeError):
    pass


class ScreenCapture:
    """Reads webcam frames on a background thread (despite the historical name).

    The thread always keeps only the newest frame, so the display never falls
    behind the camera even when detection is slower than the camera.
    """

    def __init__(self, camera_index=0, width=None, height=None):
        self.cap = cv2.VideoCapture(camera_index)  # 0 = default / front camera
        self.last_time = time.time()

        if not self.cap.isOpened():
            raise CameraError(f"Camera {camera_index} not found")

        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._error = None
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        failures = 0
        while self._running:
            ret, frame = self.cap.read()
            if not ret:
                failures += 1
                if failures > 50:
                    self._error = CameraError("Camera stopped delivering frames")
                    return
                time.sleep(0.02)
                continue
            failures = 0
            with self._lock:
                self._frame = frame
                self._frame_id += 1

    def get_frame(self, last_id=None):
        """Return (frame, frame_id) for the newest frame.

        Returns (None, last_id) if no new frame arrived since ``last_id``.
        Raises CameraError if the camera stopped working.
        """
        if self._error is not None:
            raise self._error
        with self._lock:
            if self._frame is None or self._frame_id == last_id:
                return None, last_id
            return self._frame.copy(), self._frame_id

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()
