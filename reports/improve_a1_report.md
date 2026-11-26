# Arm a1: bear/panda detector, report

**Submitted: t03 = start set + g01 + g02 + g03 + g04** (98 kept generated images: 70 positives, 28 negatives). The same sets were trained on both seeds (t02 seed 0, t03 seed 1), and both runs beat both start models on AP.

## 1. What the start model got wrong, and how I found it

I used `evaluate` on start0/start1, then `show_failures` (missed, false alarms, confused) and looked at the photos.

- **Misses (20–23% of bears/pandas), almost all "large":**
  - frame-filling close-ups: polar bear heads, a panda face, a black bear filling the frame, a sloth bear;
  - polar bears in unusual settings: lying on a rock (badly placed box, once called panda), underwater behind glass;
  - a cub next to its mother (the mother's box swallows the cub);
  - pandas partly behind bamboo, climbing, or lying on their backs;
  - 2 of the missed "bear" boxes are tree kangaroos labelled bear in D_dev. That is label noise no data can fix.
- **False alarms (17–25% of negative photos):** red pandas 53–71%, raccoons 14–43%, skunks 21–29% (this group includes a black-and-white ruffed lemur), and "other" 2/2 (a wolverine and a Tasmanian devil). Also teddy bears, a wolf and ring-tailed lemurs. The pattern: black-and-white animals get called panda, and dark or brown furry mammals get called bear.
- **Bear/panda mix-ups:** 1–2. Not a problem worth spending budget on.

## 2. Image sets (150 generated, 98 kept)

| set | what | why | kept |
|---|---|---|---|
| g01 | 60 negatives, subject "animal", free mode. 60 different captions: red panda, raccoon, skunk, wolverine, badgers, Tasmanian devil, binturong, coati, lemurs, colobus, big fluffy dogs, wolf, fox, cattle, beaver, otters, marmot, capybara, wombat, apes, boar, bison, moose, sea lion, walrus, harp seal, goat, cats, sheep | Broad hard negatives: bear- or panda-like mammals, not only D_dev's slices | **21/60**. 25 dropped because OWLv2 itself sees a bear or giant panda (7 of 8 red pandas, close-up raccoons, skunks, wolverines, badgers). 14 dropped as "animal not found". |
| g02 | 45 bears, free mode (Z-Image). About half large or frame-filling views (heads, upper bodies, lying, swimming), plus polar/black/brown/sloth/sun/Andean/Asiatic bears, cubs with mothers, two bears, occlusion, behind fences, dusk, rear views, one distant bear | Most misses are large or close-up bears. The start set's synthetic images come from FLUX layout mode, so a second generator also adds variety. | **45/45**. Boxes tight. One stray extra box in a two-polar-bear image. |
| g03 | 25 giant pandas, free mode, same idea: face close-ups, behind bamboo, lying on back, climbing, cubs, groups, rear view, snow, glass, far away, black-and-white photo | Panda misses, and to keep the class balance after g02 | **25/25**. Boxes good. |
| g04 | 20 negatives, subject "animal": black-and-white animals (tapir, ruffed lemur, Holstein, border collie, Shih Tzu, rabbit, tuxedo cat, Boston terrier, goat, colobus, husky, guinea pig, Japanese chin, Dutch belted cow) and bear-like furry ones (chow chow, Tibetan mastiff, raccoon dog, alpaca, gray cat) | t01's remaining false alarms were "panda" on black-and-white animals and "bear" on brown furry ones | **7/20**: tapir, rabbit, goat, colobus, raccoon, guinea pig, alpaca. 11 dogs, cats and cows dropped as "animal not found"; 2 ruffed lemurs dropped as bear/panda. |

## 3. Trainings (D_dev)

| model | sets | seed | AP | bear | panda | false alarms | missed |
|---|---|---|---|---|---|---|---|
| start0 | – | 0 | 53.6 | 50.7 | 56.5 | 25.0% | 19.8% |
| start1 | – | 1 | 56.2 | 53.7 | 58.6 | 17.3% | 22.6% |
| t01 | g01 g02 g03 | 0 | **64.2** | 62.1 | 66.2 | 19.2% | 19.8% |
| t02 | g01 g02 g03 g04 | 0 | **60.5** | 59.5 | 61.5 | 20.2% | 15.1% |
| t03 | g01 g02 g03 g04 | 1 | **64.1** | 64.3 | 63.9 | **15.4%** | 17.9% |
| t04 | g02 g03 (no negatives) | 1 | 58.5 | 57.4 | 59.6 | **31.7%** | 11.3% |

Seed noise from the start pair is 2.5 AP and 7.7 false-alarm points. t01 and t02 differ by only 7 negative images, yet by 3.7 AP, so I read single-run noise as roughly 3–4 AP.

**What I concluded:**
- **AP:** the full data (positives + negatives) gains 4–11 AP in all three runs (t01, t02, t03). The weakest run (60.5) still beats the better start model (56.2). The three runs average 62.9 against 54.9 for the starts, about +8, and both classes rise by similar amounts. Seed for seed, t03 beats start1 by 7.9.
- **Misses:** down in the runs with g04 (15–18% vs 20–23%). t01 did not change them, so most of the AP gain on t01 is better ranking and box placement, not recall at 0.25.
- **False alarms:** with the negatives, 15–20%, i.e. the start models' range (17–25%), perhaps slightly better; no clear change.
- **The ablation t04** (single run) shows what the negatives do. Without them, the extra positives push false alarms to 31.7% (raccoon 10/14, red panda 10/17, teddy bear 4/15), against 15.4% for t03 on the same seed. That is 16 points, about twice the seed noise. AP also falls to 58.5, within noise of start1. So positives alone buy recall at the price of false alarms, and the 28 negatives are what turn that into a net gain. With one run per arm, this is strong evidence but not proof.
- **t01 vs t02/t03** (with or without g04) is not resolvable on D_dev. I keep g04 because t02 and t03 give the most replicated evidence, and t04 shows that negatives carry weight.

## 4. Submitted model and why I trust it on unseen photos

**t03 (sets g01, g02, g03, g04).**
- **Replicated:** the same sets beat both start models on both training seeds, and both bear and panda AP rise. The gain is not one lucky run or one class.
- **Broad, not tuned to D_dev:**
  - the positives cover many bear species, poses, framings and settings, from a different generator than the start set;
  - the negatives span about 30 species, not D_dev's photos;
  - nothing was copied from D_dev images. Only the general kinds of error (large views, look-alike mammals) guided the captions.
- **It works as a whole:** the ablation shows positives and negatives balance each other. Positives raise recall, negatives keep false alarms at or below the start level.
- **Risks:**
  - red pandas remain the largest false-alarm source (35% on t03). The OWLv2 check drops almost every red panda, so the sets barely touch them.
  - the negatives contain a few raccoons and one skunk, which are also D_dev categories. They are natural look-alikes, but some of the raccoon effect may be specific to them.

## 5. Next steps with more budget

1. **Hard negatives the check blocks.** Red pandas, skunks, badgers and wolverines get dropped because OWLv2 calls them bear or giant panda, yet they are the main remaining false alarms. A check that confirms the named subject (e.g. "red panda" scores higher than "giant panda"), or a quick manual review, would let them through.
2. **Specific subjects for negatives** ("dog", "cat", "cow", "teddy bear"), not "animal". "animal" lost 25 of 80 images as "not found", mostly dogs, cats and cows.
3. **More frame-filling positives.** Polar-bear head close-ups and pandas half-hidden in bamboo are still missed. Try layout mode with boxes covering more than 80% of the frame, and amateur zoo-snapshot styles (glass, bars, dirty or yellowish zoo polar bears).
4. **At least 3 seeds per configuration,** plus separate ablations of g01 vs g04 and of the positive:negative ratio. The current single-run ablation is suggestive but noisy.
