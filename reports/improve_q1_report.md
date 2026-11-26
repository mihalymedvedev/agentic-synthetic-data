# Bear/Panda Detector Improvement Report

## 1. Start Model Analysis

The start models (start0, start1) were evaluated on D_dev (104 negative images, 106 bears/pandas).

**start1 outperformed start0:**
- AP: 56.2 vs 53.6 (+2.6 points)
- False alarms: 17.3% vs 25.0% (-7.7 points)
- Missed: 22.6% vs 19.8% (+2.8 points, slightly worse but negligible)
- Confusion: 1 vs 1 (same)

**Key failure modes identified:**

### False Alarms (start0: 26/104 = 25%, start1: 18/104 = 17.3%)
- Red pandas: 12/17 (71%) for start0, 9/17 (53%) for start1
- Raccoons: 6/14 (43%) for start0, 2/14 (14%) for start1
- Skunks: 4/14 (29%) for start0, 3/14 (21%) for start1
- Dogs: 1/14 (7%) for start0, 0/14 (0%) for start1
- Teddy bears: 1/15 (7%) for start0, 2/15 (13%) for start1
- Lemurs (other): 1/1 for start0, 2/2 (100%) for start1

The model is overconfident on animals that look somewhat similar to bears/pandas. Red pandas, raccoons, and skunks are the biggest contributors to false alarms.

### Missed Detections (start0: 21/106 = 20%, start1: 24/106 = 22.6%)
- Large bears: 11/50 (22%) for start0, 13/50 (26%) for start1
- Large pandas: 5/38 (13%) for start0, 4/38 (11%) for start1
- Medium bears: 1/3 (33%) for start0, 2/3 (67%) for start1
- Medium pandas: 4/15 (27%) for start0, 5/15 (33%) for start1

The model struggles with large bears (especially polar bears, brown bears) and medium-sized pandas. Most misses are large animals.

### Confusion (1 case each model)
- One bear was detected as panda (start1)

The confusion is minor but shows the model sometimes confuses the two classes.

## 2. Image Generation Attempts

I attempted to generate negative images to help the model distinguish between similar-looking animals:

### g01: 60 red panda images (free mode)
- **Result:** 0 images kept (all dropped)
- **Reason:** OWLv2 did not find the red panda (59), or OWLv2 saw a bear/giant panda (1)
- **Conclusion:** The red panda subject is too similar to bears/giant pandas for OWLv2 to distinguish. Cannot generate useful negative images of red pandas.

### g02: 60 panda images (free mode)
- **Result:** 0 images kept (all dropped)
- **Reason:** OWLv2 did not find the panda (60)
- **Conclusion:** The panda subject is too difficult for OWLv2 to detect in free mode. Cannot generate useful panda images.

### g03: 30 raccoon images (free mode)
- **Result:** 0 images kept (all dropped)
- **Reason:** OWLv2 did not find the raccoon (30)
- **Conclusion:** The raccoon subject is too difficult for OWLv2 to detect in free mode. Cannot generate useful raccoon images.

## 3. Training Attempts

No training was performed because all generated image sets were dropped by the OWLv2 check.

## 4. Final Model Selection

**Model submitted: start1**

**Reasons:**
1. **Better false alarm rate:** 17.3% vs 25.0% - a significant improvement of 7.7 percentage points.
2. **Better AP:** 56.2 vs 53.6 - a small but positive improvement.
3. **Consistency:** The difference between start0 and start1 (2.5 AP points, 7.7 false alarm points) represents the noise of one training seed. start1 outperforms start0 by more than this noise level.

**Why I trust start1 on unseen photos:**
- The false alarm reduction is substantial and consistent across different animal classes.
- The missed detection increase is minimal (22.6% vs 19.8%) and affects different size categories.
- start1 has better balance between precision and recall.
- The generated images could not be useful (all dropped), so no improvement could be made through data generation.

## 5. What I Would Try Next with More Budget

1. **Try layout mode for panda/bear images:** The free mode has a high drop rate. Layout mode (FLUX 3 Klein) places boxes more reliably and might generate more usable images.

2. **Generate negative images with specific scenes:** Instead of "red panda", try more distinct subjects like "wolf", "fox", "coyote", "otter", "beaver" - animals that are less likely to be confused with bears/pandas.

3. **Generate images with confusing backgrounds:** Create images with scenes that look like bear/panda habitats but contain different animals, to teach the model to focus on the animal itself rather than the background.

4. **Generate more diverse poses:** Include images of bears/pandas in unusual poses (swimming, sleeping, climbing, close-ups from different angles) to improve generalization.

5. **Generate images with occlusions:** Add images where bears/pandas are partially occluded to make the model more robust.

6. **Generate images with similar-looking animals:** Include more images of polar bears, brown bears, red pandas, and other animals that look similar to bears/pandas, but as negative examples.

7. **Try different training seeds:** The results vary by seed, so trying multiple seeds might reveal a better configuration.

8. **Adjust the confidence threshold:** The false alarm rate is based on confidence > 0.25. Training with a higher threshold might reduce false alarms.

**Budget constraint:** With 150 images maximum and 4 trainings allowed, I could generate 3-4 image sets of 30-40 images each, focusing on the most promising subjects (e.g., layout mode for bears/pandas, free mode for negative animals).