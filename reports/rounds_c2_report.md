# Bear/panda detector, arm c2: report

**Submitted model: t01** (start set + 19 generated hard negatives: red panda, raccoon, skunk, wolf). It ran 2 of 5 rounds and generated 60 of 150 images.

| model | D_dev AP | D_dev FA | D_dev missed | D_val AP | D_val FA | D_val missed |
|---|---|---|---|---|---|---|
| start0 (round 0) | 53.6 | 25.0% | 19.8% | 52.3 | 22.5% | 22.0% |
| t01 (round 1, **submitted**) | 54.3 | 12.5% | 26.4% | **55.3** | **13.0%** | 23.9% |
| t02 (round 2) | 62.5 | 12.5% | 13.2% | 54.9 | 15.0% | 22.9% |

Noise of one training (start0 vs start1): about 2 AP and 2 FA points on both splits.

## 1. What the start model got wrong, and how I found it
I used `evaluate` on start0 and start1 and looked at the `show_failures` image sheets for false alarms, misses and mix-ups.

- **False alarms were the largest error: 25% of photos without a bear or panda on D_dev.** They are concentrated on look-alike animals:
  - red panda: 12/17 photos, called bear or panda;
  - raccoon: 6/14, called bear;
  - skunk: 4/14, called panda because of the black-and-white pattern;
  - single cases: a Tasmanian devil, a wolverine, a black-and-white ruffed lemur and a wolf-like dog.
  - Cattle, cats and dogs were almost never hit.
- **Misses: 19.8% on D_dev, almost all large animals.** In the sheets:
  - frame-filling close-ups (polar bear faces, a panda face);
  - polar bears in general (lying, swimming underwater, mother with cub);
  - pandas half hidden behind bamboo;
  - a black bear lying flat.
  - A few misses are label quirks: tree kangaroos are labelled "bear", and overlapping duplicate panda boxes in one grey-scale photo.
- **Bear/panda mix-ups were rare (2).** I left them alone.

## 2. Rounds

### Round 1: broad hard negatives (no box)
**Why:** false alarms were the biggest and clearest error, and the look-alike species are generic Open Images negatives, not quirks of D_dev. I spread the set over several species, with varied settings (zoo and wild, snow, trees, night, close-up and far away) and no copies of dev photos.

| set | asked | kept by OWLv2 | why dropped |
|---|---|---|---|
| g01 red panda | 10 | 6 | 2: OWLv2 did not find it; 2: OWLv2 saw a bear or giant panda |
| g02 raccoon | 7 | 7 | none |
| g03 skunk | 5 | 5 | none |
| g04 other mammals | 8 | 1 (wolf) | wolverine, badger, ruffed lemur, Tasmanian devil, binturong: OWLv2 saw a "bear or giant panda"; chow chow, Newfoundland: OWLv2 did not find the animal |

That is **19 of 30 kept**. The check removes exactly the hardest look-alike negatives.

- **D_dev:** AP 53.6 → 54.3. False alarms 25.0% → 12.5% (red panda 71% → 24%, raccoon 43% → 21%; skunk stayed at 29%). Missed 19.8% → 26.4%, mostly large polar bears.
- **D_val:** AP 52.3 → **55.3 (+3.0)**, false alarms 22.5% → **13.0% (−9.5 points)**, missed 22.0% → 23.9%.

### Round 2: positives for the misses
**Why:** after round 1, most missed bears on D_dev were polar bears, and the other misses were frame-filling close-ups and partly hidden pandas. Polar bears are a real, broad kind of bear, so I took this to be a general gap, not a dev quirk. I wrote varied scenes in free mode (Z-Image-Turbo, a different generator from the start set's FLUX layout images).

- **g05, 18 bears, 18/18 kept.**
  - 13 polar bears: zoo ledge, pool, underwater through glass, Arctic ice, close-up head, yawning, mother and cub, wrestling, standing, from behind.
  - 5 brown or black bears: face close-up, lying flat, in a river, with a tire in a zoo, a cub in a tree.
- **g06, 12 pandas, 12/12 kept.** Frame-filling face, behind bamboo, climbing, on its back, groups, mother and cub, small in a wide mountain shot, snow, black-and-white photo, through zoo glass, head and paw cut off by the frame.
- **Label quality:** boxes were tight. One image (g06_004) has two pandas under one box.

**30 of 30 kept.**

- **D_dev:** AP 54.3 → 62.5, missed 26.4% → 13.2%, false alarms unchanged at 12.5%.
- **D_val:** AP 55.3 → **54.9 (−0.4)**, false alarms 13.0% → **15.0% (+2.0)**, missed 23.9% → 22.9%.

## 3. Why I stopped
Round 2 met the stop rule on D_val: it added less than +1.5 AP and did not cut false alarms by 3 points. I read the large D_dev gain (+8.2 AP) as selection bias. I built round 2's data by looking at D_dev's missed photos, so D_dev rewards it. D_val, which I never saw, shows no gain: both changes are within the seed noise of about 2 points. This is the effect the task warned about from the earlier hydrant/stop-sign experiments.

## 4. The submitted model and why I trust it
**t01** is the best model on D_val on both metrics: AP 55.3 and false alarms 13.0%. Its gain over start0 also shows up on D_dev, so it is not an artifact of photos I looked at.

- **False alarms:** −9.5 points on D_val is far beyond the 2-point seed noise.
- **AP:** +3.0 is just above the 1.8-point seed noise.

The added data is small and generic: 19 photos, without boxes, of common animals that look like bears or pandas (red panda, raccoon, skunk, wolf). These species are plausible in any Open Images negative set, so the effect should carry over to other data seeds and the test set.

t02 is not clearly worse; on D_val its difference from t01 is noise. I prefer t01 because:
- the decision is to be made on D_val, and t01 is ahead on both D_val metrics;
- t02's 30 extra positives showed no measurable benefit on photos I had not seen;
- t02's false alarms went up 2 points.

**Caveats:**
- Each model is one training with seed 0.
- Recall did not improve: D_val missed went 22.0% → 23.9%. The negatives probably make the model a little more conservative on unusual bears.

## 5. What I would try next with more budget
1. **Repeat seeds:** train t01 and t02 again with seed 1 to tell effect from noise before trusting a 1–3 point difference. The positives may help a little and be hidden by noise.
2. **Keep the hardest negatives:** OWLv2 dropped wolverine, badger, ruffed lemur, Tasmanian devil and binturong because it calls them bears. A species-specific check, or a check based on the generator prompt, would keep these useful images.
3. **More realistic negatives:** add skunk and red panda negatives in cluttered, amateur, partly hidden scenes; skunks did not improve at all (29%). Add teddy bear negatives.
4. **Positives without the false-alarm cost:** test whether positives raise false alarms (D_val FA went +2 with them). Try more look-alike negatives in the same round, or positives in more amateur, low-quality photo styles. The generated images look stock-clean, unlike real zoo snapshots.
5. **Layout mode for close-ups:** use it to control box size and truncation for frame-filling close-ups, a recall gap that appears in both splits.
