# Third-party models, data and code

This repo's own code is AGPL-3.0 ([LICENSE](LICENSE)). The scripts download the models and
datasets below; the repo does not redistribute them. The detectors trained here are not
distributed in this version ([weights/README.md](weights/README.md)).

## Models

| role | model | licence | how it is used |
|---|---|---|---|
| text-to-image | [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), via [mflux](https://github.com/filipstrand/mflux) | Apache-2.0 | generates training images, quantized to 8 bits, on the Mac |
| layout generation | [FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein), via mflux | FLUX Kommunity License v1.0, gated: non-commercial use; commercial generation of outputs only for users under US$5M of yearly revenue | generates training images with a box in the prompt, quantized to 8 bits, on the Mac |
| judge and local agent | [Qwen3.5-9B 4-bit](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit), via mlx-vlm and mlx-lm | Apache-2.0 | checks every generated image; plans as the local agent |
| pseudo-labels | [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble) | Apache-2.0 | boxes generated objects; checks that a negative image has no bear or panda |
| detector | [Ultralytics YOLO26n](https://github.com/ultralytics/ultralytics) | AGPL-3.0 | base weights, training and export; the reason this repo is AGPL-3.0 |

**FLUX 3 Klein.** The weights are under the FLUX Kommunity License v1.0, which has to be
accepted on the model's Hugging Face page before the first download. As mflux's notes on the
model sum it up: non-commercial use, plus commercial generation of outputs by users with less
than US$5M of gross yearly revenue, affiliates included, subject to the licence's terms. The
licence text on the model page is what counts; this repo holds no copy of it. Part of the
bear/panda detector's training data (396 layout images) was generated with the model, so the
trained detector is not distributed until it is clear what the licence allows for a model
trained on those images.

## Datasets

- **COCO 2017** (experiment A). The annotations are CC BY 4.0 (COCO Consortium). Each image
  keeps the licence its Flickr author chose, recorded per image in the annotation file. Some of
  these licences are NonCommercial or NoDerivatives.
- **Open Images V7** (experiment B). The annotations are CC BY 4.0 (Google). The images are
  listed as CC BY 2.0; Google notes that it does not guarantee this per image.

The images are downloaded by `asd-build-data` and `asd-build-bears` and are not redistributed.
The bear and panda sets are in the repo as lists of Open Images image ids
([data/yolo_bears/ids/](data/yolo_bears/ids/)): ids only, with no image and no annotation.
Report figures that show dataset photos credit each photo in
[reports/ATTRIBUTION.md](reports/ATTRIBUTION.md). Figures built on NoDerivatives photos are not
published.

## Python packages

The dependencies in `pyproject.toml` and `uv.lock` keep their own licences. uv installs them;
the repo does not vendor any of them.
