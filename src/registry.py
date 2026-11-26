from __future__ import annotations

from pathlib import Path

import cv2

from .vision import FaceEngine


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_known_faces(directory: str | Path, engine: FaceEngine, min_face_size: int = 60):
    """Encode one largest-confidence face per consented reference image."""
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(
            f"Reference-image directory does not exist: {directory}. "
            "Create it and add consented reference images."
        )

    embeddings = {}
    warnings = []
    for image_path in sorted(directory.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            warnings.append(f"Could not read image: {image_path.name}")
            continue

        detections = engine.detect_faces(image)
        if not detections:
            warnings.append(f"No face detected in: {image_path.name}")
            continue

        x1, y1, x2, y2 = detections[0].box
        face = image[y1:y2, x1:x2]
        if face.shape[0] < min_face_size or face.shape[1] < min_face_size:
            warnings.append(f"Face crop too small in: {image_path.name}")
            continue

        identity = image_path.stem.strip()
        if not identity:
            warnings.append(f"Empty identity name in: {image_path.name}")
            continue
        if identity in embeddings:
            warnings.append(
                f"Duplicate identity '{identity}'; only the first image is used."
            )
            continue
        embeddings[identity] = engine.get_embedding(face)

    return embeddings, warnings
