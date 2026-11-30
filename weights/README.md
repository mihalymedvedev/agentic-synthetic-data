# Weights

The model card of the bear/panda detector trained in this repo. **The two weight files are not
distributed in this version.** Part of the training data was generated with FLUX 3 Klein. Its
licence, the FLUX Kommunity License v1.0, allows non-commercial use, and the commercial
generation of outputs only to users under a revenue limit. The detector is not published until
it is clear what that licence allows for a model trained on those images
([THIRD_PARTY.md](../THIRD_PARTY.md)). [docs/reproduce.md](../docs/reproduce.md) trains the
detector, and [docs/edge.md](../docs/edge.md) exports it.

| file | what | size |
|---|---|---|
| `bears_panda_yolo26n.pt` | Ultralytics YOLO26n checkpoint (FP16 weights): for PyTorch, re-export or further fine-tuning | 5.5 MB |
| `bears_panda_yolo26n_int8.onnx` | ONNX, INT8 with the detection head in FP32. Input 1x3x640x640 RGB, 0 to 1. Output 1x6x8400 candidate boxes: NMS runs after it | 3.4 MB |

- **Sizes:** each file's own. [reports/edge.md](../reports/edge.md) has 5.4 MB for the PyTorch
  model: it measured its own copy of the checkpoint (`runs/edge/bears.pt`), which holds the same
  weights in a file 37 kB smaller.
- **Classes:** 0 bear, 1 panda.
- **Training:** the training supervisor's recipe, on data seed 0 (see the main README). The
  recipe is lr0 0.0008 with mosaic off for the last 500 of 988 steps. Training started from
  this repo's base detector, which learned 77 COCO classes. The training images were:
  - 50 real Open Images photos per class;
  - 200 real look-alike photos with no box, a random sample of Open Images': mostly dogs
    and cats;
  - 396 FLUX 3 Klein layout images;
  - 136 Z-Image-Turbo look-alikes with no box.
- **D_test, 640 x 640 input:**

  | | AP50-95 x 100 | look-alikes with a detection (conf 0.25) | bears and pandas missed |
  |---|---|---|---|
  | `.pt` | 58.6 | 17.1% | 19.9% |
  | `int8.onnx` | 56.9 | 17.4% | 22.7% |

- **Use, once the files are here:**
  - `make demo IMAGES=<folder of photos>`;
  - `uv run python scripts/demo.py --weights <file> --images <folder>`;
  - or `YOLO("weights/bears_panda_yolo26n.pt").predict(...)`.
- **Licence:**
  - The code that trains and exports the detector is AGPL-3.0, like Ultralytics YOLO.
  - Part of the training data was generated with FLUX 3 Klein (FLUX Kommunity License v1.0:
    non-commercial use, and commercial generation of outputs only under a revenue limit). See
    [THIRD_PARTY.md](../THIRD_PARTY.md).
  - The Open Images annotations are CC BY 4.0, and the images are listed as CC BY 2.0.
- **Limits:** the detector learned from 50 real images per class. It misses about one bear or
  panda in five and fires on about one look-alike image in six, on D_test, which has about as
  many photos of each look-alike kind, on purpose
  ([the premise](../docs/experiment_b.md#the-premise-a-skewed-training-set)). Do not use it
  where a miss or a false alarm matters.
