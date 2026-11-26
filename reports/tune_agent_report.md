# Bear/panda YOLO26n fine-tune: recipe tuning report

## 1. Submitted recipe

**Run r06**, config: `lr0 = 0.0008, close_mosaic_steps = 500`. Everything else is default: AdamW, linear decay, 1000 planned steps (988 trained, 38 epochs), freeze 0, mosaic 1.0, scale 0.5, mixup 0, real_repeat 1, synth_neg on, synth_pos off. The run was not stopped early.

r04 is the same recipe with train_seed 0. Both are shown so the comparison is two seeds against two seeds.

| recipe | seed | dev AP | bear | panda | false alarms % | missed % |
|---|---|---|---|---|---|---|
| default (ref0) | 0 | 57.3 | 55.6 | 58.9 | 12.5 | 21.7 |
| default (ref1) | 1 | 58.8 | 59.1 | 58.5 | 10.6 | 24.5 |
| **default, mean** | | **58.05** | 57.4 | 58.7 | 11.6 | 23.1 |
| lr0 0.0008 + close_mosaic 500 (r04) | 0 | 60.1 | 56.3 | 63.9 | 9.6 | 24.5 |
| lr0 0.0008 + close_mosaic 500 (**r06, submitted**) | 1 | 61.2 | 60.5 | 61.9 | 12.5 | 21.7 |
| **submitted recipe, mean** | | **60.65** | 58.4 | 62.9 | 11.1 | 23.1 |

The submitted recipe beats the default by +2.6 AP on the 2-seed mean. Per seed, the gains are +2.8 on seed 0 and +2.4 on seed 1, and both seeds of the new recipe score above both default seeds. The default's seed spread is 1.5 points, so this gain is larger than single-training noise. The mean false-alarm rate is unchanged (11.1% vs 11.6%) and well under the 14.5% limit.

## 2. All runs

FA = false alarms on D_dev look-alikes at conf 0.25; the limit is 14.5%.

| run | change vs default | seed | steps | dev AP | FA % | ok | conclusion |
|---|---|---|---|---|---|---|---|
| ref0 | default | 0 | 988 | 57.3 | 12.5 | yes | Baseline. The D_dev curve dips hard after warmup (22.0 at step 208) and jumps once mosaic switches off. |
| ref1 | default | 1 | 988 | 58.8 | 10.6 | yes | Baseline; 1.5-point seed noise. |
| r01 | real_repeat=3 | 0 | 992 | 55.5 | **20.2** | no | Upweighting the 92 real positives did not help AP (within noise, slightly lower) and pushed false alarms far over the limit, because the look-alike negatives lose relative weight. Rejected. |
| r02 | steps=1500 | 0 | 1508 | 57.7 | **16.3** | no | A 50% longer schedule gives no AP gain. The model gets more confident on look-alikes, so false alarms exceed the limit. The default length is enough. |
| r03 | lr0=0.0008 | 0 | 988 | 58.4 | 13.5 | yes | The final AP is within noise of the default, but the curve is far smoother: 54.0 vs 43.1 at step 416 (same seed), with no post-warmup collapse. Kept as the base for the next runs. |
| r04 | lr0=0.0008, close_mosaic 500 | 0 | 988 | 60.1 | 9.6 | yes | Identical to r03 up to step 494; the longer no-mosaic phase then adds +1.7 AP and 3.9 points fewer false alarms. Best candidate. |
| r05 | lr0=0.0008, close_mosaic 750 | 0 | 988 | 57.7 | 14.4 | yes (barely) | Mosaic on only for the first ~240 steps: AP falls back and false alarms reach the limit. Mosaic in the first half is useful regularization, so 750 overshoots. |
| r06 | lr0=0.0008, close_mosaic 500 | 1 | 988 | **61.2** | 12.5 | yes | Replicate of r04 on another seed: confirmed (+2.4 vs ref1). **Submitted.** |
| r07 | close_mosaic 500 only (default lr) | 0 | 988 | 58.7 | **18.3** | no | Ablation. Identical to ref0 up to step 494. The longer no-mosaic phase at the default lr gains only +1.4 AP (noise-level) and pushes false alarms far over the limit. The lower lr is needed for this change to work. |

Budget: 7440 of 8000 steps used (5452 of mine plus the free reference runs). The remaining 560 steps could not fit another full replicate (988), so I left them unused rather than run a short, unrepresentative recipe.

## 3. What I learned

- **The binding constraint is false alarms, not AP.** Every change that made the model fit the positives harder pushed the look-alike false-alarm rate up: 3x real images (20.2%), 1.5x steps (16.3%), and a long no-mosaic phase at high lr (18.3%). Most of these gave little or no AP in return. A random search over these knobs will often land in this region and be disqualified or have to choose a weaker run.
- **Learning rate.** The default AdamW lr (0.00167) is too aggressive for this fine-tune: D_dev collapses right after warmup (ref0: 34.8 → 22.0, ref1 also dips) and recovers only as the LR decays. Halving it (0.0008) removed the collapse and gave a higher curve throughout. Alone, it did not change the final AP beyond noise (r03 58.4 vs 57.3/58.8). Its value is that it makes the later fine-tuning phase safe. Confidence: medium-high on the training dynamics (paired same-seed curves); low on any standalone effect on the final AP.
- **Mosaic schedule.** The clearest lever. D_dev photos show whole, fairly large animals, and every run jumps +3–4 points when mosaic switches off. Doubling the no-mosaic phase to about half the run (500 of 988 steps), at the lower lr, gave +1.7 AP over r03 on the same seed and cut false alarms. Two seeds confirm the combined effect (+2.4 and +2.8 vs the paired default seeds). The dose is not monotonic: 750 is worse, so some mosaic is needed early. Confidence: fairly high for the combination; medium for 500 being the exact optimum (I only tried 260/500/750).
- **The two changes interact.** close_mosaic 500 at the default lr (r07) starts the no-mosaic phase at lr ≈ 9e-4 and overfits to the positives (18.3% FA). At lr0 0.0008, the same phase starts at ≈ 4e-4 and gives better AP with fewer false alarms. Hence the recipe: a gentler LR, and a long clean fine-tuning phase on un-mosaicked images in the second half.
- **Does not help:** longer schedules (1500 steps) and more weight on real images (real_repeat 3). Both raise false alarms with no AP gain.
- **Not tested** (budget): optimizer SGD, cos_lr, freeze, scale, mixup, synth_pos, synth_neg off. I would expect synth_neg off and synth_pos on to raise false alarms, based on the "dilute the negatives → more false alarms" pattern seen in r01, but that is untested.
- **Noise caveat:** D_dev is 194 images. A ±1.5 AP spread and ±2 points of false alarms (≈2 of the 104 look-alike images) are single-training noise. Only the submitted recipe has two seeds. Every other conclusion rests on one seed, and the stronger ones on paired same-seed comparisons, where runs are identical up to the point where the change takes effect.

## 4. Early stops

None. Every run was watched to the end. No run was clearly worse than the default at the same point while there was still budget to gain. The candidates (r03–r06) were at or above the default curve throughout. r01, r02, r05 and r07 tracked the default's AP curve, and their false-alarm problem only shows in the final evaluation, which watch does not report during training. Because the LR schedule and the mosaic switch-off follow the planned steps, stopping these runs at mid-training would also have produced weaker, non-comparable recipes.

## 5. Next steps with more budget

1. A third and fourth seed of the submitted recipe, and of close_mosaic 400 and 600, to locate the optimum of the mosaic schedule.
2. A finer lr sweep around the new schedule (0.0005, 0.0011) with close_mosaic 500, and cos_lr, which lowers the LR earlier and may be a cheaper way to get the same "gentle second half".
3. synth_pos=true on top of the recipe. More positive diversity could cut the still-high miss rate (~22%), but false alarms need watching.
4. mixup 0.1–0.2 or a smaller scale gain as an alternative regularizer to mosaic, aimed at the false-alarm rate.
5. freeze 5–11, to test whether keeping the early COCO features frozen reduces look-alike false alarms at a small AP cost. That would buy headroom to use the stronger fitting knobs.
