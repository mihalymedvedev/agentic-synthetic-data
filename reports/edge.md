# Edge export: the bear/panda detector as ONNX FP32 and INT8

The training supervisor's recipe, data seed 0 (D_test AP 58.9 in reports/tune.md, measured there with rectangular batches). Measured on an Apple M3 Max. D_test: AP50-95 x 100 over bear and panda, 640x640 square input for every format; look-alikes: share of D_test images without a bear or panda that get a detection at confidence 0.25. Latency: batch 1, inference only, median (90th percentile) of 200 runs.

| model | runtime | file, MB | D_test AP | look-alikes with a detection | missed | latency, ms |
|---|---|---|---|---|---|---|
| PyTorch FP32 | MPS (GPU) | 5.4 | 58.6 | 17.1% | 19.9% | 17.5 (19.1) |
| PyTorch FP32 | CPU | 5.4 | 58.6 | 17.1% | 19.9% | 40.9 (42.1) |
| ONNX FP32 | ONNX Runtime, CPU, all cores | 9.9 | 58.6 | 17.1% | 19.9% | 15.2 (15.3) |
| ONNX FP32 | ONNX Runtime, CPU, 1 thread | 9.9 | 58.6 | 17.1% | 19.9% | 72.8 (74.3) |
| ONNX FP32 | ONNX Runtime, CoreML provider | 9.9 | 58.6 | 17.1% | 19.9% | 3.4 (3.7) |
| ONNX INT8 | ONNX Runtime, CPU, all cores | 3.1 | 0.0 | 0.0% | 100.0% | 10.0 (10.2) |
| ONNX INT8 | ONNX Runtime, CPU, 1 thread | 3.1 | 0.0 | 0.0% | 100.0% | 30.6 (30.9) |
| ONNX INT8, head in FP32 | ONNX Runtime, CPU, all cores | 3.4 | 56.9 | 17.4% | 22.7% | 10.7 (11.0) |
| ONNX INT8, head in FP32 | ONNX Runtime, CPU, 1 thread | 3.4 | 56.9 | 17.4% | 22.7% | 35.9 (36.5) |
