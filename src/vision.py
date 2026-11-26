from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import Settings


@dataclass(frozen=True)
class FaceDetection:
    box: tuple[int, int, int, int]
    confidence: float


def clamp_box(box, width: int, height: int) -> Optional[tuple[int, int, int, int]]:
    """Clamp an xyxy box to image bounds; return None for an empty box."""
    x1, y1, x2, y2 = (int(value) for value in box)
    x1 = max(0, min(x1, width))
    y1 = max(0, min(y1, height))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def match_embedding(known_embeddings: dict[str, np.ndarray], candidate: np.ndarray, threshold: float):
    """Return (identity, distance); never identify a face when no reference exists."""
    candidate = np.asarray(candidate, dtype=np.float32).reshape(-1)
    if candidate.size == 0 or not np.isfinite(candidate).all():
        return "Unknown", float("inf")

    norm = float(np.linalg.norm(candidate))
    if norm <= 1e-12:
        return "Unknown", float("inf")
    candidate = candidate / norm

    best_name = "Unknown"
    best_distance = float("inf")
    for name, known in known_embeddings.items():
        known = np.asarray(known, dtype=np.float32).reshape(-1)
        if known.shape != candidate.shape or not np.isfinite(known).all():
            continue
        known_norm = float(np.linalg.norm(known))
        if known_norm <= 1e-12:
            continue
        distance = float(np.linalg.norm((known / known_norm) - candidate))
        if distance < best_distance:
            best_name, best_distance = name, distance

    if best_distance > threshold:
        return "Unknown", best_distance
    return best_name, best_distance


class FaceEngine:
    """OpenCV SSD face detector + ONNX embedding extractor."""

    def __init__(self, settings: Settings):
        self.settings = settings.validate()
        required = [
            self.settings.face_prototxt,
            self.settings.face_detector_weights,
            self.settings.facenet_onnx,
        ]
        missing = [str(path) for path in required if not Path(path).is_file()]
        if missing:
            formatted = "\n".join(f"  - {path}" for path in missing)
            raise FileNotFoundError(
                "Required face-recognition model file(s) are missing:\n"
                f"{formatted}\nSee Models/README.md for setup instructions."
            )

        try:
            self.detector = cv2.dnn.readNetFromCaffe(
                str(self.settings.face_prototxt),
                str(self.settings.face_detector_weights),
            )
        except cv2.error as exc:
            raise RuntimeError(f"Could not load the Caffe face detector: {exc}") from exc

        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(
                str(self.settings.facenet_onnx),
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise RuntimeError(f"Could not load the FaceNet ONNX model: {exc}") from exc

        inputs = self.session.get_inputs()
        if not inputs:
            raise RuntimeError("The FaceNet ONNX model has no input tensor.")
        self.input_name = inputs[0].name
        self.output_names = [item.name for item in self.session.get_outputs()]
        if not self.output_names:
            raise RuntimeError("The FaceNet ONNX model has no output tensor.")

        # If the ONNX export has fixed NCHW dimensions, use them instead of assuming 368.
        shape = inputs[0].shape
        if len(shape) == 4 and shape[1] == 3:
            self.input_layout = "NCHW"
            height_dim, width_dim = shape[2], shape[3]
        elif len(shape) == 4 and shape[3] == 3:
            self.input_layout = "NHWC"
            height_dim, width_dim = shape[1], shape[2]
        else:
            self.input_layout = "NCHW"
            height_dim = width_dim = None

        self.input_height = (
            height_dim if isinstance(height_dim, int) and height_dim > 0
            else self.settings.embedding_height
        )
        self.input_width = (
            width_dim if isinstance(width_dim, int) and width_dim > 0
            else self.settings.embedding_width
        )

    def detect_faces(self, image: np.ndarray) -> list[FaceDetection]:
        if image is None or image.size == 0 or image.ndim != 3:
            return []
        height, width = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(image, (300, 300)),
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0),
        )
        self.detector.setInput(blob)
        detections = self.detector.forward()
        faces = []

        for index in range(detections.shape[2]):
            confidence = float(detections[0, 0, index, 2])
            if confidence < self.settings.detection_confidence:
                continue
            raw_box = detections[0, 0, index, 3:7] * np.array(
                [width, height, width, height], dtype=np.float32
            )
            box = clamp_box(raw_box, width, height)
            if box is not None:
                faces.append(FaceDetection(box=box, confidence=confidence))

        return sorted(faces, key=lambda item: item.confidence, reverse=True)

    def get_embedding(self, face_image: np.ndarray) -> np.ndarray:
        if face_image is None or face_image.size == 0:
            raise ValueError("Cannot create an embedding from an empty face crop.")
        resized = cv2.resize(face_image, (self.input_width, self.input_height))
        if self.settings.embedding_color_order == "RGB":
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        tensor = resized.astype(np.float32) / 255.0
        if self.settings.embedding_normalization == "minus_one_one":
            tensor = (tensor * 2.0) - 1.0
        if self.input_layout == "NCHW":
            tensor = np.transpose(tensor, (2, 0, 1))
        tensor = tensor[None, ...]

        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        embedding = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        if embedding.size == 0 or not np.isfinite(embedding).all():
            raise RuntimeError("FaceNet returned an empty or non-finite embedding.")
        norm = float(np.linalg.norm(embedding))
        if norm <= 1e-12:
            raise RuntimeError("FaceNet returned a zero-length embedding.")
        return embedding / norm
