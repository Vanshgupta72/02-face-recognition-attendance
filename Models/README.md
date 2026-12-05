# Required model files

The current application expects these exact files in this folder:

1. `deploy.prototxt` — OpenCV Caffe SSD face detector architecture.
2. `res10_300x300_ssd_iter_140000.caffemodel` — matching detector weights.
3. `facenet (1).onnx` — FaceNet-compatible ONNX embedding model (tracked using Git LFS).

The repository contains a Git LFS pointer for `facenet (1).onnx`. A pointer is not the model binary itself. After cloning, install Git LFS and verify that the large object was downloaded successfully. The two Caffe detector files must also be obtained from a trusted source before the full pipeline can run.

## Git LFS setup

```bash
git lfs install
git lfs pull
git lfs ls-files
```

Check that `Models/facenet (1).onnx` is the actual binary on disk, not a small text pointer. The repository pointer records the expected object size as 153,722,287 bytes; verify the download against the trusted model source.

## FaceNet preprocessing compatibility

The current application defaults to BGR channel order, `[0, 1]` normalization, and NCHW tensor layout. These defaults were retained from the earlier implementation. FaceNet exports differ: some require RGB and/or normalization to `[-1, 1]`. Confirm the exact model's input contract and embedding output before using it for recognition.

The application inspects fixed ONNX input dimensions when available. Dynamic input dimensions use the configured 368×368 fallback. A model loading successfully does not prove that preprocessing or the recognition threshold is correct.

## Model provenance and safety

Obtain model files only from a source whose authenticity and license you can verify. Check license and attribution requirements before redistribution. Do not commit private reference face images or attendance records.
