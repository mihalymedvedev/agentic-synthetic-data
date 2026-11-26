# Judge vs. human: `runs/gen/judge_pool`

187 images that pseudo_label kept and a person labelled; 135 good (72%).

## Current rule (score >= 0.15 and box agreement)

| accuracy | precision | recall | Cohen's kappa | judge pass, human good | pass, bad | fail, good | fail, bad |
|---|---|---|---|---|---|---|---|
| 78% | 85% | 85% | 0.45 | 115 | 21 | 20 | 31 |

Precision: share of passed images a person calls good (how clean the training data is). Recall: share of good images that pass (how much is thrown away).

## The judge's versions

| judge | images | precision | recall | Cohen's kappa |
|---|---|---|---|---|
| v1, the first judge (`judge_v1.json`) | all 187 | 72% | 90% | -0.03 |
| v2, the current judge (`judge.json`) | all 187 | 85% | 85% | 0.45 |
| v2, the current judge | the 65 held out by judge_probe.py | 85% | 89% | 0.55 |

The current judge's checks and threshold were chosen on the other images (every 3rd image of each class and mode was held out). reports/judge_probe.md scores those checks on the same held-out images from the first judge's answers and the probe's own answers to the new questions, so its numbers differ a little: the current judge asked every question again.

## Threshold sweep

| threshold | with box agreement: precision | recall | kappa | score only: precision | recall | kappa |
|---|---|---|---|---|---|---|
| 0.05 | 77% | 90% | 0.22 | 75% | 93% | 0.16 |
| 0.1 | 81% | 87% | 0.38 | 80% | 90% | 0.33 |
| 0.15 | 85% | 85% | 0.45 | 83% | 87% | 0.43 |
| 0.2 | 85% | 79% | 0.41 | 83% | 81% | 0.38 |
| 0.25 | 87% | 72% | 0.38 | 85% | 73% | 0.37 |
| 0.3 | 89% | 67% | 0.38 | 88% | 68% | 0.37 |
| 0.35 | 91% | 58% | 0.33 | 90% | 59% | 0.33 |
| 0.4 | 90% | 53% | 0.28 | 90% | 54% | 0.29 |
| 0.45 | 90% | 47% | 0.25 | 90% | 49% | 0.26 |
| 0.5 | 91% | 43% | 0.22 | 91% | 44% | 0.23 |
| 0.55 | 91% | 39% | 0.20 | 91% | 39% | 0.20 |
| 0.6 | 93% | 29% | 0.15 | 93% | 29% | 0.15 |
| 0.65 | 94% | 21% | 0.11 | 94% | 21% | 0.11 |
| 0.7 | 94% | 12% | 0.06 | 94% | 12% | 0.06 |
| 0.75 | 100% | 9% | 0.05 | 100% | 9% | 0.05 |
| 0.8 | 100% | 5% | 0.03 | 100% | 5% | 0.03 |
| 0.85 | 0% | 0% | 0.00 | 0% | 0% | 0.00 |
| 0.9 | 0% | 0% | 0.00 | 0% | 0% | 0.00 |
| 0.95 | 0% | 0% | 0.00 | 0% | 0% | 0.00 |

Best kappa with box agreement: 0.45 at threshold 0.15 (precision 85%, recall 85%).

## Which check carries the signal (ROC AUC against the person)

| signal | AUC | images |
|---|---|---|
| score | 0.77 | 187 |
| p_present | 0.64 | 187 |
| p_real | 0.47 | 187 |
| p_crop | 0.66 | 187 |
| p_place | 0.69 | 187 |
| p_extra | 0.71 | 117 |
| p_complete | 0.60 | 187 |
| iou_ground | 0.62 | 187 |

## Per class and mode (SQL on DuckDB)

```sql
WITH j AS (
    SELECT * FROM judge_scores
    WHERE folder = $folder
      AND run_id = (SELECT max(run_id) FROM judge_scores WHERE folder = $folder)
)
SELECT h.class_name, h.mode, count(*) AS n,
       avg(CASE WHEN h.verdict = 'good' THEN 1 ELSE 0 END) AS human_good,
       avg(CASE WHEN j.passed THEN 1 ELSE 0 END) AS judge_pass,
       avg(CASE WHEN j.passed = (h.verdict = 'good') THEN 1 ELSE 0 END) AS agree
FROM human_labels h JOIN j USING (image_id)
WHERE h.folder = $folder
GROUP BY ALL ORDER BY ALL
```

| class | mode | images | human: good | judge: pass | agree |
|---|---|---|---|---|---|
| fire hydrant | free | 27 | 96% | 100% | 96% |
| fire hydrant | insert | 21 | 62% | 71% | 81% |
| fire hydrant | layout | 22 | 86% | 100% | 86% |
| parking meter | free | 26 | 65% | 77% | 73% |
| parking meter | insert | 7 | 29% | 0% | 71% |
| parking meter | layout | 16 | 44% | 31% | 62% |
| stop sign | free | 27 | 81% | 81% | 70% |
| stop sign | insert | 21 | 48% | 52% | 76% |
| stop sign | layout | 20 | 95% | 70% | 75% |

Why the person rejected images: other 37, box 9, unreal 6

Disagreements (41): `reports/judge_agreement.jpg` (caption: judge score and verdict, then the person's verdict and reason).
