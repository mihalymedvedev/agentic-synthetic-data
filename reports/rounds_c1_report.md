# Bear/panda detector — arm c1 report

**Submitted model: t03** (start set + g01–g09, 90 generated images, 81 kept).
D_val: AP 52.3 → **57.7** (+5.4), false alarms 22.5% → **8.5%** (−14.0 points) vs start0.

## 1. What the start model got wrong, and how I found it
I ran `evaluate` on start0/start1 and looked at `show_failures` sheets for false alarms, misses and confusions.
- **False alarms (25% of negative photos)** came almost all from look-alike animals: red pandas (12–15 of 17 fired, as bear and as panda), raccoons (36–43%), skunks (21–29%), plus a wolverine and a Tasmanian devil ("other", 2/2). Teddy bears, dogs, cats and cattle rarely fired. The sheets showed red pandas in trees or on bamboo platforms boxed as bear; skunks and a ruffed lemur boxed as panda.
- **Misses (~20%)** were mostly polar bears (close-up heads, lying in zoo enclosures, swimming). The rest were frame-filling close-ups of pandas, pandas behind bamboo, a black bear lying flat, and overlapping animals (mother and cub, pairs of pandas) whose boxes merged. A few D_dev labels are questionable: tree kangaroos labelled bear, and a polar-bear mother not labelled while her cub is.
- Bear/panda mix-ups were negligible (1–2).

## 2. Rounds (D_val decides; D_dev explains)
All sets use free mode (Z-Image-Turbo) with explicit scene captions.

| round | sets (kept/generated) | what and why | D_dev AP / FA / missed | D_val AP / FA / missed |
|---|---|---|---|---|
| 0 start0 | – | – | 53.6 / 25.0% / 19.8% | 52.3 / 22.5% / 22.0% |
| 1 t01 | g01 red panda 11/14, g02 raccoon 9/9, g03 skunk 7/7 | Hard negatives for the species behind most false alarms. Varied poses and settings, including red pandas with bamboo and on branches. | 56.5 / 13.5% / 24.5% | 53.9 / 14.5% / 24.8% (+1.6 AP, −8.0 FA) |
| 2 t02 | g04 polar bear 12/14, g05 panda 9/9, g06 brown/black bear 7/7 | Positives for the missed groups (polar bears, close-ups, occluded pandas, bears lying flat or in water) and to win back the recall round 1 cost. | 59.7 / 15.4% / 15.1% | 55.9 / 14.0% / 20.6% (+2.0 AP) |
| 3 t03 | g07 bear groups/distant 8/8, g08 panda groups/distant 8/8, g09 misc look-alikes 5/14 | Overlapping groups (boxes were merging) and medium/small animals in wide scenes. Also broader negatives: Tasmanian devil, ring-tailed lemurs, civet, groundhog, beaver. | 61.6 / 12.5% / 17.0% | **57.7 / 8.5% / 23.9%** (+1.8 AP, −5.5 FA) |
| 4 t04 | g10 bear 16/16, g11 panda 14/14 | All positives, broad: glass, bars, fences, B&W, occlusion, back views, more bear species. Aimed at D_val recall. | 64.8 / 16.3% / 15.1% | 58.1 / 10.5% / 21.1% (+0.4 AP, +2.0 FA) |

What I saw in the generated sets:
- **g09** used the generic subject "animal", and OWLv2 then saw "a bear or giant panda" in the most bear-like images (wolverine, badgers, ruffed lemur, binturong, honey badger, a red panda) and dropped 8 of 14. Naming the species as the subject, as in g01–g03, kept 27 of 30. This is the main lesson for generating negatives here.
- OWLv2 drops extreme close-ups (2 of 14 polar bears), so frame-filling heads are hard to get past the check.
- One g08 image boxes two hugging pandas as a single box (small label noise). Everything else I inspected had tight, correct boxes.

## 3. Why I stopped
Round 4 added only +0.4 AP on D_val and raised false alarms by 2.0 points, so the stop rule (≥ +1.5 AP or ≥ 3-point FA cut) ended the run after 4 rounds, with 120 of 150 images used.

## 4. The model I submit and why I trust it
**t03, not t04.** The two differ by +0.4 AP on D_val in t04's favour, well inside one training's noise (~1.8–2.1 points). t04 is worse on false alarms on both splits (D_val +2.0, D_dev +3.8). There is also a concrete mechanism: t04 newly fires on plush toys (5 of 15 teddy-bear photos on D_dev vs 2, mostly as panda). Round 4's clean, front-facing synthetic pandas plausibly taught "soft round face = panda". Its +3.2 AP on D_dev did not carry over to D_val, which fits the dev-overfitting warning.

t03 is the last model whose round passed the rule on D_val. Its gains over start0 are large compared with the noise: +5.4 AP and −14 FA points on D_val, against seed noise of about 2. They also built up steadily: every round 1–3 improved D_val on at least one metric by more than the threshold.

Its data is broad rather than fitted to D_dev's photos: whole classes of look-alike species as negatives, and many bear species, poses, group compositions and scales as positives. That should carry over to other real-photo seeds, whose negatives come from the same kinds of Open Images categories.

Caveat: t03's D_val miss rate (23.9%) is about the start model's (22.0%). Its AP gain comes mostly from fewer confident false positives and better localization, not from higher recall.

## 5. What I would try next with more budget
- **Recall without paying in false alarms:** pair each positive round with a few matched negatives, such as teddy bears and plush pandas, red pandas on bamboo, and black-and-white animals. That should stop the detector learning shortcuts like plush look → panda or bamboo → panda.
- **Use species names as subjects for every negative** (wolverine, badger, ruffed lemur, binturong). Those were dropped under "animal" and are among the hardest real negatives.
- **Make positives look more like real photos:** amateur zoo snapshots with clutter, real motion blur, low light, heavy occlusion, and true edge crops. Free mode largely ignored blur and crop instructions, so it may be worth trying layout mode for these.
- **More medium and small animals**, since 27% of medium pandas are missed.
- **Check how much is luck:** retrain the chosen data with a second training seed before committing. Single-run differences under ~2 points can't be told apart from noise here.
