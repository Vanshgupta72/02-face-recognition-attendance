# Required model files

Place the following compatible model files in this folder:

1. `deploy.prototxt` — OpenCV Caffe SSD face detector architecture.
2. `res10_300x300_ssd_iter_140000.caffemodel` — matching detector weights.
3. `facenet.onnx` — FaceNet-compatible ONNX embedding model.

The original uploaded project did not include these files. Obtain them only from a trusted source and check each model's license and attribution requirements before redistribution.

## Important FaceNet preprocessing compatibility

The original source resized face crops to 368×368, retained BGR channel order, scaled pixels to `[0, 1]`, and fed an NCHW tensor to ONNX. The updated application preserves those defaults for compatibility. However, FaceNet exports differ: some require RGB and/or normalization to `[-1, 1]`. Confirm the exact model's expected input preprocessing and embedding output before using it for real attendance.

The application inspects fixed ONNX NCHW input dimensions and uses them when available. For dynamic input dimensions, the configured 368×368 default is used.
