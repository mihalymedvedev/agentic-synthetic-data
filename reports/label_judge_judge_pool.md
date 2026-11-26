# pseudo_label + judge_images: `runs/gen/judge_pool`

Base-class labeller: {'kind': 'yolo', 'threshold': 0.2}. Judge threshold 0.5, grounding IoU 0.7.

| class | mode | images | kept by pseudo_label | passed the judge | mean judge score | mean IoU with request | other-class boxes per kept image |
|---|---|---|---|---|---|---|---|
| fire hydrant | free | 27 | 27 | 27 | 0.96 | - | 3.2 |
| fire hydrant | insert | 27 | 21 | 21 | 0.98 | 0.67 | 6.7 |
| fire hydrant | layout | 27 | 22 | 22 | 0.98 | 0.77 | 4.0 |
| parking meter | free | 27 | 26 | 26 | 0.92 | - | 5.4 |
| parking meter | insert | 27 | 7 | 5 | 0.59 | 0.42 | 4.4 |
| parking meter | layout | 27 | 16 | 13 | 0.89 | 0.53 | 5.0 |
| stop sign | free | 27 | 27 | 22 | 0.71 | - | 4.0 |
| stop sign | insert | 27 | 21 | 19 | 0.81 | 0.61 | 4.2 |
| stop sign | layout | 27 | 20 | 14 | 0.65 | 0.65 | 5.0 |

Why images failed the judge (weakest check): ground 3, p_crop 2, p_extra 12, p_present 1

Review sheet: `reports/label_judge_judge_pool.jpg`
