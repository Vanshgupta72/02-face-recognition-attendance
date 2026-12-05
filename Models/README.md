# Required model files

The current application configuration expects these exact files in this directory:

1. `deploy.prototxt` — OpenCV Caffe SSD face-detector architecture.
2. `res10_300x300_ssd_iter_140000.caffemodel` — matching detector weights.
3. `facenet (1).onnx` — FaceNet-compatible ONNX embedding model.

## Git LFS model file

The repository tracks `facenet (1).onnx` through Git LFS. A small pointer file in the GitHub web interface is expected; it is not the model binary itself.

After cloning, install Git LFS and retrieve the model object:

```bash
git lfs install
git lfs pull
git lfs ls-files
```

Check that the local ONNX file is the real model binary, not a text pointer. Compare its size and SHA-256 checksum with the trusted source from which the model was obtained.

The two Caffe detector files are not present in this repository listing and must be supplied separately from a trusted source.

## FaceNet preprocessing compatibility

The application defaults to BGR channel order, `[0, 1]` normalization, and an NCHW tensor layout. These defaults were retained for compatibility with the earlier implementation. FaceNet exports differ: some require RGB and/or normalization to `[-1, 1]`. Confirm the exact ONNX model's expected preprocessing and embedding output before running recognition.

The application inspects fixed ONNX input dimensions when available. Dynamic input dimensions use the configured 368×368 fallback. A model loading successfully does not prove that its preprocessing contract is correct.

## Model provenance and privacy

Obtain models only from a source whose authenticity and license you can verify. Retain the required attribution and licensing notices. Do not commit private reference face images or attendance records.
