# Edge export

The detector exported here is the bear and panda detector of the training supervisor, an agent
that tuned the training recipe
([experiment_b.md](experiment_b.md#training-supervisor-an-agent-tunes-the-detector)): its
recipe, trained on data seed 0, the first draw of the real training photos. The export is
[scripts/edge_export.py](../scripts/edge_export.py) (`make edge`).
- **The head:** YOLO26 has an end-to-end head, which outputs final boxes, and a one-to-many
  head, which outputs candidate boxes for non-maximum suppression (NMS) to thin out. The trained
  model uses the second (Ultralytics' `end2end` is off), so the exported graph outputs 8400
  candidate boxes, and NMS runs after it.
- **INT8:** ONNX Runtime's static quantization, with quantize-dequantize (QDQ) nodes and
  per-channel weights, calibrated on 200 training images picked at random (seed 0).
- **Report:** [reports/edge.md](../reports/edge.md).

| model | runtime | file, MB | AP | false alarms | latency, ms |
|---|---|---|---|---|---|
| PyTorch | MPS (GPU) | 5.4 | 58.6 | 17.1% | 17.5 |
| ONNX FP32 | ONNX Runtime, CoreML provider | 9.9 | 58.6 * | 17.1% * | **3.4** |
| ONNX FP32 | ONNX Runtime, CPU, all cores | 9.9 | 58.6 | 17.1% | 15.2 |
| ONNX FP32 | ONNX Runtime, CPU, 1 thread | 9.9 | 58.6 | 17.1% | 72.8 |
| ONNX INT8, whole graph | ONNX Runtime, CPU, 1 thread | 3.1 | 0.0 | 0.0% | 30.6 |
| ONNX INT8, head in FP32 | ONNX Runtime, CPU, all cores | 3.4 | 56.9 | 17.4% | 10.7 |
| ONNX INT8, head in FP32 | ONNX Runtime, CPU, 1 thread | 3.4 | **56.9** | 17.4% | **35.9** |

- **AP:** mAP50-95 x 100 on the test set, D_test, on a 640 x 640 square input.
- **False alarms:** the share of D_test's 339 photos without a bear or panda that get a box at
  confidence 0.25.
- **Latency:** batch 1, inference only, without preprocessing or NMS: the median of 200 runs on
  one image, on an Apple M3 Max.
- **\*** The same FP32 graph as the CPU rows: AP and false alarms were measured with the CPU
  provider.

- **The FP32 export loses nothing.** AP and false alarms are the same as in PyTorch. The `.pt`
  file is smaller because Ultralytics stores FP16 weights in it.
- **The CoreML provider is 4.5 times faster than all CPU cores.** ONNX Runtime's CoreML
  execution provider hands the graph to Apple's Core ML, which can use the GPU and the Neural
  Engine. AP was measured with the CPU provider, not this one.
- **Quantizing the whole graph breaks the detector:** AP 0, with every bear and panda missed.
  The head's box and class-score outputs do not survive 8-bit quantization here. Keeping the
  head (layer `model.23`) in FP32 gives:
  - AP 56.9, which is -1.7;
  - a 2.9 times smaller file, and 2.0 times faster inference on one CPU thread;
  - 0.3 points more false alarms and 2.8 points more missed bears and pandas.
- **The INT8 model and the PyTorch checkpoint are not distributed in this version.** Their
  model card, [weights/README.md](../weights/README.md), has the training data, the scores and
  the reason: part of the training data comes from FLUX 3 Klein, whose licence limits
  commercial use ([THIRD_PARTY.md](../THIRD_PARTY.md)).
- **`make demo` runs the INT8 model,** once it is in `weights/` or exported to `runs/edge/`.
  - Pass a folder of photos: `make demo IMAGES=<folder>`.
  - Without a folder, once the bear and panda photos are downloaded (`asd-build-bears`), it
    runs on six D_test images picked at random with a fixed seed. It finds the three pandas,
    misses a bear lying on its back, and calls a wolverine a bear.
  - [scripts/demo.py](../scripts/demo.py) also takes `--weights`.
- **Caveats.**
  - These are measurements on a Mac, not on an edge device. One CPU thread stands in for a
    small edge CPU.
  - There is no TensorRT or Jetson run. There is no Core ML INT8 either, because Ultralytics'
    Core ML export needs numpy 2.3.5 or older, while this project uses 2.5.
