# Experiment B: a new bear/panda detector

Seed 0, 1000 optimizer steps per arm, from the base detector. D_test: 117 bear and 125 panda images (Open Images, labels checked) plus 339 look-alike images.
Synthetic set S: 396 FLUX 3 layout images kept of 400 (4 without a matching OWLv2 box).

| Arm | Bear AP | Panda AP | Mean | Panda → bear | Bear → panda | Missed | Negatives with a detection |
|---|---|---|---|---|---|---|---|
| Base detector (COCO 'bear' output) | - | - | - | 45% | 0% | 38% | 25% |
| real10 | 20.5 | 25.8 | 23.1 | 1% | 0% | 68% | 5% |
| real50 | 46.6 | 44.5 | 45.5 | 3% | 3% | 23% | 23% |
| synth | 31.0 | 29.1 | 30.0 | 0% | 1% | 61% | 9% |
| real10_synth | 43.7 | 40.7 | 42.2 | 1% | 3% | 35% | 19% |
| real50_synth | 51.1 | 50.6 | 50.9 | 1% | 1% | 24% | 35% |

AP50-95 × 100 on D_test. Confusion at confidence 0.25, IoU 0.5. D_dev:

- real10: bear 17.0, panda 29.8, 143 epochs, 16 min
- real50: bear 49.7, panda 53.9, 100 epochs, 16 min
- synth: bear 21.6, panda 27.6, 53 epochs, 17 min
- real10_synth: bear 49.5, panda 46.2, 50 epochs, 16 min
- real50_synth: bear 50.7, panda 56.5, 45 epochs, 17 min
