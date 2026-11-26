# Labeller for the other 77 classes on synthetic images

base_val: 500 images, 3503 ground-truth boxes of the 77 base classes. Class-aware matching at IoU 0.5.

| Labeller | s/image | threshold | precision | recall | F1 | boxes/image |
|---|---|---|---|---|---|---|
| base detector | 0.01 | 0.05 | 0.29 | 0.53 | 0.37 | 12.8 |
| base detector | 0.01 | 0.1 | 0.42 | 0.47 | 0.44 | 7.8 |
| base detector | 0.01 | 0.15 | 0.52 | 0.43 | 0.47 | 5.8 |
| base detector | 0.01 | 0.2 **(best F1)** | 0.59 | 0.40 | 0.47 | 4.8 |
| base detector | 0.01 | 0.25 | 0.65 | 0.37 | 0.47 | 4.0 |
| base detector | 0.01 | 0.3 | 0.69 | 0.34 | 0.46 | 3.5 |
| base detector | 0.01 | 0.4 | 0.78 | 0.30 | 0.43 | 2.6 |
| base detector | 0.01 | 0.5 | 0.84 | 0.25 | 0.38 | 2.1 |
| base detector | 0.01 | 0.6 | 0.88 | 0.20 | 0.33 | 1.6 |
| OWLv2 | 0.26 | 0.05 | 0.13 | 0.85 | 0.23 | 44.8 |
| OWLv2 | 0.26 | 0.1 | 0.25 | 0.76 | 0.38 | 20.9 |
| OWLv2 | 0.26 | 0.15 | 0.35 | 0.62 | 0.45 | 12.4 |
| OWLv2 | 0.26 | 0.2 | 0.44 | 0.51 | 0.47 | 8.1 |
| OWLv2 | 0.26 | 0.25 **(best F1)** | 0.53 | 0.43 | 0.47 | 5.6 |
| OWLv2 | 0.26 | 0.3 | 0.62 | 0.37 | 0.46 | 4.1 |
| OWLv2 | 0.26 | 0.4 | 0.78 | 0.28 | 0.41 | 2.5 |
| OWLv2 | 0.26 | 0.5 | 0.86 | 0.19 | 0.32 | 1.6 |
| OWLv2 | 0.26 | 0.6 | 0.92 | 0.11 | 0.20 | 0.8 |

Ground truth: 7.0 boxes per image.
- base detector: best F1 0.47 at 0.2 (precision 0.59, recall 0.40)
- OWLv2: best F1 0.47 at 0.25 (precision 0.53, recall 0.43)
