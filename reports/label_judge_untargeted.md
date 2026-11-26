# pseudo_label + judge_images: `runs/gen/untargeted`

Base-class labeller: {'kind': 'yolo', 'threshold': 0.2}. Judge threshold 0.15, grounding IoU 0.7.

| class | mode | images | kept by pseudo_label | passed the judge | mean judge score | mean IoU with request | other-class boxes per kept image |
|---|---|---|---|---|---|---|---|
| fire hydrant | layout | 34 | 34 | 34 | 0.70 | 0.77 | 5.4 |
| parking meter | free | 48 | 48 | 28 | 0.30 | - | 5.6 |
| stop sign | free | 36 | 36 | 26 | 0.37 | - | 3.5 |

Why images failed the judge (weakest check): ground 7, p_complete 13, p_crop 1, p_extra 8, p_real 1

Review sheet: `reports/label_judge_untargeted.jpg`
