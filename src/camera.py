from __future__ import annotations

import queue
import threading
import time

import cv2


class CameraWorker:
    """Owns the camera in a background thread and sends processed frames to the UI."""

    def __init__(self, service, camera_index=0, width=1280, height=720, max_queue_size=2):
        self.service = service
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.frames = queue.Queue(maxsize=max_queue_size)
        self.errors = queue.Queue()
        self._stop_event = threading.Event()
        self._thread = None
        self._capture = None

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="FaceAttendanceCamera", daemon=True)
        self._thread.start()

    def stop(self, timeout=3.0):
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _publish_latest(self, item):
        try:
            self.frames.put_nowait(item)
        except queue.Full:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            try:
                self.frames.put_nowait(item)
            except queue.Full:
                pass

    def _run(self):
        capture = None
        try:
            capture = cv2.VideoCapture(self.camera_index)
            self._capture = capture
            if not capture.isOpened():
                raise RuntimeError(
                    f"Could not open camera index {self.camera_index}. "
                    "Check camera permissions and whether another app is using it."
                )
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

            while not self._stop_event.is_set():
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera frame capture failed.")
                processed, name, distance = self.service.process_frame(frame)
                self._publish_latest((processed, name, distance))
        except Exception as exc:
            self.errors.put(str(exc))
        finally:
            if capture is not None:
                capture.release()
            self._capture = None

    def get_latest_frame(self):
        latest = None
        while True:
            try:
                latest = self.frames.get_nowait()
            except queue.Empty:
                return latest
