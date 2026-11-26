# Arm a2 – report

**Submitted:** `t04` = start set + g01 + g02 + g03 + g04 (114 generated images kept, all free mode; 150/150 images and 4/4 trainings used).

**Headline:** all four trainings with my sets beat both start models on D_dev AP. The gains are +6.9 to +7.9 points against the start model with the same training seed, about 3x the 2.5-point seed noise. The gain is mostly on bear (+9 to +13). The false-alarm rate did **not** improve: the confusers that cause most false alarms (red pandas) could not get through the OWLv2 check as negatives.

---

## 1. What the start model got wrong, and how I found it

I used `evaluate` on start0/start1, then `show_failures` (false_alarms, missed, confused) on both, looking at the image sheets.

- **False alarms (25.0% / 17.3%)** come almost entirely from bear/panda look-alike animals:
  - Red panda: 12/17 and 9/17, fired as both bear and panda, often at confidence > 0.8.
  - Raccoon: 6/14 and 2/14.
  - Skunk: 4/14 and 3/14.
  - Images captioned skunk or raccoon that are in fact black-and-white ruffed lemurs and ring-tailed lemurs.
  - "Other" (a wolverine and a Tasmanian devil, 2/2), a wolf-like dog, and teddy bears.
  - Cats and cattle hardly fire.
- **Misses (19.8% / 22.6%)** are mostly *large* bears:
  - Polar bears: frame-filling head close-ups, polar bears lying down, a polar bear swimming seen through aquarium glass, and overlapping polar bear mother/cub pairs.
  - Black bears lying on a road or seen head-on.
  - Bears in water.
  - Panda close-ups at odd angles, pandas half hidden in bamboo, and pandas in trees. Medium-size pandas are missed 27–33% of the time.
  - Some misses are localisation failures: one box drawn over two overlapping animals, or a box too loose to match.
- **Bear/panda mix-ups** are negligible (0–2).
- **D_dev label noise:** one photo of two tree kangaroos is labelled as 2 bears. Every model misses them, and I did not try to "fix" that.

## 2. Image sets generated

| set | subject / mode | n | kept | what and why |
|---|---|---|---|---|
| g01 | no box ("look-alike animal"), free | 54 | **18** | Hard negatives across the confuser categories: red panda (17 prompts), raccoon, skunk, ring-tailed and ruffed lemur, wolverine, Tasmanian devil, badger, wolf, dogs, koala, binturong, wombat, teddy bear and others. Varied poses, framing and settings. |
| g02 | bear, free | 48 | **48** | Broad bear positives aimed at the miss types: polar bears (close-up head, lying, swimming underwater behind glass, on ice, with cub), black bears (head-on, close-up, lying on a road, climbing, cubs), brown bears and grizzlies (river, water, standing, far away), sloth/sun/spectacled/Asiatic black bears. Also occlusion by trees and fences, night trail-cam, black-and-white, motion blur. |
| g03 | panda, free | 40 | **40** | Broad panda positives: frame-filling and upside-down close-ups, bamboo occlusion, in trees, lying and sleeping, pairs, mother and cub, cubs, snow, from behind, through glass, dim indoor, black-and-white, blur, foreground branches. |
| g04 | bear, free | 8 | **8** | Overlapping groups: polar bear mother with cubs, polar bear pairs touching, brown bear sow with three cubs, two black bear cubs, three grizzlies overlapping. Every model up to then missed this scene type. |

**What happened to g01:** the OWLv2 check dropped 30 images because it "sees a bear or giant panda". That was almost every red panda (only 1 of about 17 survived, seen from behind), both ruffed lemurs, and the wolverine: exactly the strongest confusers. Another 6 were dropped because I set the subject to "look-alike animal", and OWLv2 uses the subject as its query. That was my mistake: a specific subject name or plain "animal" would have kept them. The 18 kept are raccoons (7), skunks (4), ring-tailed lemurs (3), a wolf, a beaver, a capybara and one red panda.

**Labels:** I checked them with `show_images`. Boxes are tight and overlapping animals get separate boxes, including in g04. `show_images` shows at most 16 images per set, so I visually checked only the first 16 of g02 and g03 (and all of g01's kept images and g04).

**One generator shortfall:** prompts asking for an animal "small in the frame" still mostly came out medium or large. Free mode does not control size well.

## 3. Trainings (D_dev; AP = mean AP50-95 x 100, FA = false-alarm rate, missed = missed-box rate)

| model | sets | seed | AP | bear | panda | FA | missed |
|---|---|---|---|---|---|---|---|
| start0 | – | 0 | 53.6 | 50.7 | 56.5 | 25.0% | 19.8% |
| start1 | – | 1 | 56.2 | 53.7 | 58.6 | 17.3% | 22.6% |
| t01 | g01 g02 g03 | 0 | 61.4 | 60.0 | 62.8 | 21.2% | 23.6% |
| t02 | g01 g02 g03 | 1 | 63.3 | 63.1 | 63.5 | 18.3% | 20.8% |
| t03 | g01 g02 g03 g04 | 0 | 60.5 | 60.6 | 60.4 | 24.0% | 17.9% |
| **t04** | g01 g02 g03 g04 | 1 | **64.1** | **67.1** | 61.1 | 20.2% | **14.2%** |

- **t01 → t02 (same sets, two seeds).** AP gain against the same-seed start model is +7.8 (seed 0) and +7.1 (seed 1); mean 62.4 vs 54.9. That is about 3x the seed noise, so the positive sets are a real AP gain, mostly on bear. False alarms (mean 19.7% vs 21.2%) and misses at 0.25 (22.2% vs 21.2%) did not move beyond noise. So the gain is in ranking and box quality (AP50-95), not in the threshold counts. Red panda false alarms stayed at 35–53%, as expected since red pandas couldn't be added as negatives.
- **t03 / t04 (+g04, two seeds).** Mean AP 62.3: the same as without g04.
  - Misses fell at both seeds: 23.6 → 17.9 (seed 0) and 20.8 → 14.2 (seed 1), mainly large bears (15 → 10, 13 → 8). That is about 2x the miss-rate seed noise (about 3–4 points). Several overlapping polar bear cases are now found.
  - False alarms rose slightly at both seeds (+2.8 and +1.9 points, i.e. 2–3 photos), well within the 7.7-point false-alarm noise.
  - Conclusion: g04 makes the detector find more of the bears in group photos without an AP cost. The false-alarm increase is not distinguishable from noise but goes the same way at both seeds.
- **Seed-matched gain over start for all four trainings:** +7.8, +7.1, +6.9, +7.9.

## 4. The model I submit and why I trust it on unseen photos

**t04** (sets g01+g02+g03+g04).

- **The gain is replicated, not one lucky run.** Every training with these sets beat both start models by 4–10 AP: two seeds for the three-set version, two for the four-set version.
- **The sets are broad, not fitted to D_dev.** They are 96 bear and panda images over many species, framings, poses and photo conditions, made with a second generator (Z-Image-Turbo) beside the layout-mode start set, plus 18 general negatives. Prompts describe generic photo situations, not D_dev's particular photos.
- **g04 is the one targeted set.** I wrote it after seeing D_dev's overlapping polar bear misses, so part of its miss reduction may be D_dev-specific. But it is only 8 images of a very common real-world scene (mothers with cubs, bears side by side), and it did not cost AP.
- **I chose the four-set version over the three-set version on misses.** AP is tied (62.3 vs 62.4 mean) and false alarms are within noise; misses are about 6 points lower at both seeds.
- **t04's own numbers are inflated by selection.** t04 is also the best single D_dev model (64.1 AP, 14.2% missed), but picking the maximum of four runs is optimistic. Expect the retrained gain to look more like the four-run average, roughly +7 AP over start.
- **Caveat: false alarms are not fixed.** Red pandas (and ruffed lemurs, wolverines) still fire on 35–53% of photos, and I expect the same on the test set.

## 5. What I would try next with more budget

1. **Red panda / ruffed lemur / wolverine negatives** are the biggest remaining error, and the OWLv2 check blocks them. First, probe with `subject="red panda"` (6 images) to see whether a precise subject query changes the drop rate. If not, look for red panda views that pass (from behind, partly hidden, at a distance; 1 of about 17 passed). If the check could be changed, compare the subject's OWLv2 score against "giant panda" and "bear" instead of rejecting on any bear/panda hit.
2. **More negatives that pass reliably:** raccoons, skunks, ring-tailed lemurs, plus teddy bears, plush toys, black cattle and buffalo, and fluffy dogs, which still fire at 7–20%. Use specific subject names. Then an ablation of the negatives at two seeds; I could not afford one, so g01's effect alone is unmeasured.
3. **Pandas in trees and far away (medium size, still 20–40% missed):** use layout mode, where the box size is set by the prompt; free mode would not make small animals.
4. **More polar bears** (lying, head close-ups, wet or yellowish fur) and more overlapping groups, with an ablation against the free-mode set to see whether box quality or diversity drives the AP gain.
5. **Always two training seeds per variant:** single-run differences under about 3 AP or 8 false-alarm points are not findings on this D_dev.
