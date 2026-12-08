# Face Recognition Attendance System

[![CI](https://github.com/Vanshgupta72/02-face-recognition-attendance/actions/workflows/ci.yml/badge.svg)](https://github.com/Vanshgupta72/02-face-recognition-attendance/actions/workflows/ci.yml)

A local camera-based attendance application using OpenCV SSD face detection, FaceNet-compatible ONNX embeddings, and Excel attendance records. The original CustomTkinter desktop interface has been refactored to use a shared recognition service.

## Features

- OpenCV DNN face detection with confidence filtering and image-boundary clipping.
- ONNX embedding inference with zero-vector and non-finite output checks.
- Cosine-equivalent Euclidean comparison for L2-normalized embeddings.
- Unknown-person rejection using a configurable distance threshold.
- Same-day duplicate attendance prevention.
- Excel persistence with atomic replacement and clear read/write errors.
- CustomTkinter GUI with camera processing in a background worker.
- Camera/model initialization occurs only when the app is launched, not when modules are imported.
- Centralized project-relative paths and configurable camera/threshold settings.

## Recognition workflow

```mermaid
flowchart TD
    A[Webcam frame] --> B[OpenCV face detection]
    B --> C[Highest-confidence face selection]
    C --> D[Face crop and ONNX embedding]
    D --> E[Embedding validation and matching]
    E --> F{Known identity within threshold?}
    F -- Yes --> G[Record same-day attendance once]
    F -- No --> H[Keep identity unknown]
    G --> I[Atomic Excel workbook update]
```

This diagram describes the intended local processing flow. Running it end to end still requires the external detector files, the actual ONNX model binary from Git LFS, consented reference images, and a webcam.

## Requirements

- Python 3.10+
- A webcam
- The three model files described in [`Models/README.md`](Models/README.md)
- Consented reference face images in `known_images/`

The repository tracks the FaceNet ONNX file through Git LFS. The two Caffe face-detector files and consented reference images are not included. The application cannot run end to end until those missing assets are supplied and the ONNX binary has been retrieved with Git LFS.

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Add required assets

- Retrieve the tracked ONNX model with `git lfs install` followed by `git lfs pull`.
- Supply the two Caffe detector files (`deploy.prototxt` and `res10_300x300_ssd_iter_140000.caffemodel`) in `Models/` from a trusted source.
- Put one consented reference image per identity into `known_images/`, such as `known_images/Alex.jpg`.
- Ensure the ONNX preprocessing contract matches the configured defaults or update `src/config.py`.

See:
- [`Models/README.md`](Models/README.md)
- [`known_images/README.md`](known_images/README.md)

## Run

```powershell
python app.py
```

Choose a different camera index or recognition threshold:

```powershell
python app.py --camera 1 --threshold 1.10 --confidence 0.45
```

Press **STOP CAMERA** to release the camera, or close the window to stop and exit.

## Attendance output

Attendance is written to:

```text
data/attendance.xlsx
```

The file has `Name` and `Timestamp` columns. A person is marked at most once per calendar day. The `data/` folder is ignored by Git to protect attendance records.

## Tests

Run model-independent tests:

```powershell
python -m unittest discover -s tests -v
```

These tests cover bounding-box clipping, embedding matching, unknown rejection, invalid embeddings, and attendance duplicate prevention. They do not claim to validate the supplied FaceNet model's accuracy or real webcam behavior.

## Project structure

```text
.
├── app.py
├── main.py
├── src/
│   ├── config.py
│   ├── vision.py
│   ├── registry.py
│   ├── attendance.py
│   ├── service.py
│   ├── camera.py
│   └── ui.py
├── tests/
├── Models/             # FaceNet ONNX is tracked with Git LFS; Caffe detector files are external
├── known_images/       # private biometric images intentionally not committed
├── data/               # attendance workbook intentionally not committed
└── legacy/             # exact original scripts
```

## Privacy, consent, and security

Face embeddings and reference photographs are biometric data. Use this system only with informed consent and a legitimate, clearly communicated purpose. Provide a non-biometric attendance alternative, restrict access to images and attendance records, define retention and deletion periods, secure backups, and comply with applicable laws and institutional policies.

This is an educational prototype, not a certified or production-ready biometric access-control system. It has no liveness detection or anti-spoofing protection; a photograph or replay may fool a basic face-matching pipeline. Do not use it as the sole basis for consequential decisions.

## Known limitations

- Recognition quality depends on the exact FaceNet ONNX model, training preprocessing, reference-image quality, camera conditions, and a properly calibrated threshold.
- The threshold value is not universal. Calibrate it using consented validation data and measure false acceptance and false rejection rates before any real deployment.
- The application currently processes the highest-confidence detected face in each frame, consistent with the original single-attendee workflow.
- No liveness detection, multi-factor verification, role-based access, or encrypted workbook storage is implemented.
