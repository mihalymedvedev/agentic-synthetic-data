# pseudo_label + judge_images: `runs/gen/smoke`

Base-class labeller: {'kind': 'yolo', 'threshold': 0.2}. Judge threshold 0.5, grounding IoU 0.7.

| class | mode | images | kept by pseudo_label | passed the judge | mean judge score | mean IoU with request | other-class boxes per kept image |
|---|---|---|---|---|---|---|---|
| fire hydrant | free | 4 | 4 | 4 | 0.98 | - | 5.0 |
| fire hydrant | insert | 4 | 4 | 3 | 0.95 | 0.77 | 7.2 |
| fire hydrant | layout | 4 | 3 | 3 | 0.98 | 0.73 | 4.3 |
| parking meter | free | 4 | 4 | 4 | 0.91 | - | 6.5 |
| parking meter | insert | 4 | 1 | 0 | 0.44 | 0.45 | 8.0 |
| parking meter | layout | 4 | 2 | 2 | 0.88 | 0.50 | 1.0 |
| stop sign | free | 4 | 4 | 4 | 0.83 | - | 3.2 |
| stop sign | insert | 4 | 3 | 2 | 0.65 | 0.66 | 8.7 |
| stop sign | layout | 4 | 4 | 4 | 0.91 | 0.86 | 6.0 |

Why images failed the judge (weakest check): ground 1, p_extra 1, p_real 1

Review sheet: `reports/label_judge_smoke.jpg`
