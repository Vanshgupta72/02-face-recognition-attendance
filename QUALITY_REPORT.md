# Engineering and Verification Report

## Source audit

The uploaded archive contained two implementations (a standalone camera loop and a CustomTkinter frontend), README, requirements, and placeholder folders. It did not contain model weights, reference face images, or attendance records.

## Code changes

- Removed import-time camera/model initialization.
- Consolidated face detection, embedding extraction, matching, and attendance into reusable modules.
- Added project-relative, centralized configuration with validation.
- Added clipped bounding boxes, confidence sorting, and multiple-face detection output (the service currently processes the highest-confidence face).
- Added zero-vector, non-finite embedding, and embedding-dimension checks.
- Added ONNX input shape inspection and NCHW/NHWC layout handling for fixed channel dimensions.
- Kept the original BGR + `[0, 1]` preprocessing as the default for compatibility; model-specific preprocessing must still be confirmed.
- Added explicit unknown rejection.
- Added same-day duplicate prevention, case-insensitive names, locked workbook access, and atomic Excel writes.
- Moved camera capture and inference into a background worker with a bounded frame queue.
- Added camera startup/read error reporting and stop/close cleanup.
- Preserved both original source files under `legacy/`.
- Added documentation, model/reference-image instructions, privacy guidance, requirements, and `.gitignore`.

## Verification completed

- Python compilation: all 15 Python files passed.
- Automated unit tests: 7 passed.
- Attendance workbook create/write/reload and same-day duplicate tests: passed.
- Face matching, unknown rejection, invalid embedding, dimension mismatch, and bounding-box clipping tests: passed.
- Core module import test: passed; importing the application modules does not start a camera.
- `app.py --help`: verified separately.
- ZIP archive integrity and clean-extraction test suite: verified separately.

## Not verified (assets/hardware absent)

- Real Caffe face-detector inference: the detector `.prototxt` and `.caffemodel` were not included.
- Real FaceNet ONNX inference: `facenet.onnx` was not included.
- Reference face encoding: no known images were included.
- Live camera/GUI behavior: requires a local webcam and desktop display.
- Exact FaceNet input preprocessing and recognition threshold: must be confirmed/calibrated against the specific ONNX export and consented validation samples.

## Privacy and security

Face images and embeddings are biometric data. Obtain informed consent, provide an alternative attendance method, restrict access, define retention/deletion, and comply with applicable law and institutional policy. This prototype has no liveness detection or anti-spoofing and must not be represented as secure biometric authentication.
