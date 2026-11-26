from __future__ import annotations

import numpy as np

from .attendance import AttendanceStore
from .vision import FaceEngine, match_embedding


class FaceAttendanceService:
    def __init__(self, engine: FaceEngine, known_embeddings: dict, attendance: AttendanceStore, threshold: float):
        self.engine = engine
        self.known_embeddings = known_embeddings
        self.attendance = attendance
        self.threshold = threshold

    def process_frame(self, frame):
        """Return annotated frame and (name, distance) for the best detected face."""
        detections = self.engine.detect_faces(frame)
        if not detections:
            return frame, "Unknown", float("inf")

        # Keep the highest-confidence face, matching the original single-person workflow.
        detection = detections[0]
        x1, y1, x2, y2 = detection.box
        face_crop = frame[y1:y2, x1:x2]
        name, distance = "Unknown", float("inf")

        if face_crop.size and min(face_crop.shape[:2]) >= 30:
            embedding = self.engine.get_embedding(face_crop)
            name, distance = match_embedding(
                self.known_embeddings, embedding, self.threshold
            )
            if name != "Unknown":
                self.attendance.mark_attendance(name)

        cv2_label = name if name != "Unknown" else "Unknown"
        import cv2
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(
            frame,
            cv2_label,
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )
        return frame, name, distance
