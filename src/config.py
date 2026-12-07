import math
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    """Central configuration. Paths are resolved from the project root."""

    project_root: Path = PROJECT_ROOT
    known_images_dir: Path = PROJECT_ROOT / "known_images"
    models_dir: Path = PROJECT_ROOT / "Models"
    attendance_file: Path = PROJECT_ROOT / "data" / "attendance.xlsx"
    face_prototxt: Path = PROJECT_ROOT / "Models" / "deploy.prototxt"
    face_detector_weights: Path = PROJECT_ROOT / "Models" / "res10_300x300_ssd_iter_140000.caffemodel"
    facenet_onnx: Path = PROJECT_ROOT / "Models" / "facenet (1).onnx"

    detection_confidence: float = 0.45
    recognition_distance_threshold: float = 1.10
    embedding_width: int = 368
    embedding_height: int = 368
    # Kept compatible with the original code. Confirm these against the ONNX model's
    # training/export preprocessing contract before real deployment.
    embedding_color_order: str = "BGR"
    embedding_normalization: str = "zero_one"
    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    frame_interval_ms: int = 30

    def validate(self):
        if not math.isfinite(self.detection_confidence) or not 0.0 < self.detection_confidence <= 1.0:
            raise ValueError("detection_confidence must be finite and in (0, 1].")
        if not math.isfinite(self.recognition_distance_threshold) or self.recognition_distance_threshold <= 0:
            raise ValueError("recognition_distance_threshold must be finite and positive.")
        if self.embedding_width <= 0 or self.embedding_height <= 0:
            raise ValueError("Embedding dimensions must be positive.")
        if self.embedding_color_order not in {"BGR", "RGB"}:
            raise ValueError("embedding_color_order must be BGR or RGB.")
        if self.embedding_normalization not in {"zero_one", "minus_one_one"}:
            raise ValueError("embedding_normalization must be zero_one or minus_one_one.")
        if self.camera_index < 0:
            raise ValueError("camera_index must be non-negative.")
        if self.camera_width <= 0 or self.camera_height <= 0:
            raise ValueError("Camera dimensions must be positive.")
        return self
