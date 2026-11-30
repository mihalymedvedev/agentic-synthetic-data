# Attribution

Some images in `reports/` show photos from public datasets. Those photos are not covered by
this repository's licence (AGPL-3.0); each keeps its own licence, listed below. The charts, the
generated images, and the boxes, labels and captions drawn over the photos were made for this
project.

## Licences that apply

- **Open Images V7 photos:** listed by Open Images as Creative Commons Attribution 2.0 Generic
  (CC BY 2.0, https://creativecommons.org/licenses/by/2.0/).

## reports/figures/loop/

The step-by-step figure in [docs/how_it_works.md](../docs/how_it_works.md#one-run-step-by-step)
shows three photos from Open Images V7, in steps 1 and 4 (`1_*.jpg`, `4_*.jpg`), from the
development split: two look-alike animals that the detector mistook for a bear or a panda, and a
panda it missed. Steps 2 and 3 show generated images. The README shows the raccoon's and the
skunk's. Each photo was cropped and resized to a 600 × 400 px tile, and the detector's boxes were
drawn on it. The image ID links to the copy Open Images distributes; the author, title and Flickr
page come from Open Images' image metadata.

| # | Open Images image ID | split | author | photo (Flickr page) | licence | steps |
|---|---|---|---|---|---|---|
| 1 | [48f817aa9d64b0b8](https://open-images-dataset.s3.amazonaws.com/validation/48f817aa9d64b0b8.jpg) | validation | [koorosh B](https://www.flickr.com/people/50823081@N08/) | [Mr Racoon ( Sigma 70-200 apo hsm )](https://www.flickr.com/photos/50823081@N08/5717596994/) | CC BY 2.0 | 1, 4 |
| 2 | [7e8cce5c8452258a](https://open-images-dataset.s3.amazonaws.com/validation/7e8cce5c8452258a.jpg) | validation | [Reynosa Blogs](https://www.flickr.com/people/bloggers/) | [zorrillo](https://www.flickr.com/photos/bloggers/7826498544) | CC BY 2.0 | 1, 4 |
| 3 | [7d819a9b9a563e7b](https://open-images-dataset.s3.amazonaws.com/validation/7d819a9b9a563e7b.jpg) | validation | [Owen Byrne](https://www.flickr.com/people/ojbyrne/) | [Panda Sleeping](https://www.flickr.com/photos/ojbyrne/2632062081) | CC BY 2.0 | 1, 4 |

## Images without dataset photos

- **Charts:** `ablation_agents.png`, `ablation_mode.png`, `ablation_n.png`, `ablation_share.png`,
  `bears_tradeoff.png`, `tune_runs.png`, `ft_curve.png`, `ft_curve_adamw1e-3.png`,
  `ft_curve_adamw1e-3_wb0.png` and `tune_replay.gif`.
- **Generated images** (Z-Image-Turbo and FLUX 3 Image Klein; licences in
  [THIRD_PARTY.md](../THIRD_PARTY.md)): `figures/bears_examples.jpg`, `figures/extra_boxes.jpg`,
  `figures/modes.jpg`, `figures/pm_fix.jpg` and `figures/small.jpg`, the tiles in
  `figures/bearning/`, and the tiles of steps 2 and 3 in `figures/loop/` (`2_*.jpg`, `3_*.jpg`).

Figures that edit COCO photos under a NoDerivatives licence are not published.
