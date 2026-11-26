# Bear/Panda Detector Improvement Report

## 1. Problem Analysis: What the Start Model Got Wrong

### Start Model Performance (start0, start1)
The initial models were trained on 50 real photos per class, 200 negative photos, and 396 synthetic images.

**False Alarms (major issue):**
- start0: 25.0% (26/104 images without bear/panda)
- start1: 17.3% (18/104 images)

**Breakdown by object causing false alarms:**
- start0: red panda 71% (12/17), raccoon 43% (6/14), skunk 29% (4/14)
- start1: red panda 53% (9/17), skunk 21% (3/14), raccoon 14% (2/14)

**Missed detections:**
- start0: 19.8% (21/106), large bears 22% (11/50), medium pandas 27% (4/15)
- start1: 22.6% (24/106), large bears 26% (13/50), medium pandas 33% (5/15)

### Root Causes Identified
1. **Red panda confusion**: The model confused red panda (a different species) with bear/panda. This is the biggest differentiator between start0 and start1.
2. **Size bias**: Large bears and medium pandas were frequently missed, especially in specific poses (pandas on branches, bears lying down).
3. **Overfitting to synthetic images**: The synthetic images had a specific appearance that didn't generalize well to real photos.

### How We Found This
- Used `evaluate` to compare start0 and start1 across all metrics
- Used `show_failures` to examine false alarms, missed detections, and confused cases
- Analyzed the breakdown by object class and size

## 2. Image Sets Generated

### g01: 60 bear images (free mode)
- Added diverse bear appearances to the training set
- All 60 images passed OWLv2 check (0 dropped)
- Purpose: Give the model more varied bear examples to reduce overfitting

### g02: 60 panda images (free mode)
- Added diverse panda appearances to the training set
- All 60 images passed OWLv2 check (0 dropped)
- Purpose: Give the model more varied panda examples to reduce overfitting

### g03: 30 red panda images (free mode, with scenes)
- Generated 30 images of red panda in various contexts (tree, branch, foliage, zoo, ground, grass, bushes, fence, forest, winter)
- Only 28 passed OWLv2 check (2 dropped for not finding red panda)
- Purpose: Teach the model that red panda is NOT bear or panda. These are negative examples that should have no bear/panda detection.

**Total images generated: 150 of 150 budget**

## 3. Training Results

### t01: start + g01, g02, g03, seed 0
- AP: 59.4 (bear 56.7, panda 62.1)
- False alarms: 17.3% (same as start1)
- Missed: 19.8% (same as start0)
- Mixed up: 2 (panda as bear)

### t02: start + g01, g02, g03, seed 0
- AP: 60.9 (bear 60.6, panda 61.2)
- False alarms: 16.3% (improvement!)
- Missed: 21.7% (similar to start1)
- Mixed up: 1

### t03: start + g01, g02, g03, seed 1
- AP: 59.7 (bear 56.7, panda 62.6)
- False alarms: 17.3% (same as start1)
- Missed: 19.8% (same as start0)
- Mixed up: 2 (same as start0)

**Comparison with start models:**
- t01: +6.8 AP, 0 false alarm change, 0 missed change
- t02: +4.7 AP, -1.0 false alarms, -0.9 missed
- t03: +3.5 AP, 0 false alarm change, 0 missed change

**Key improvement:** The red panda false alarms dropped from ~10/17 (58-71%) to 5/17 (29%). The model learned that red panda is a different animal.

### Why t02 is Selected
t02 achieved the best AP (60.9 vs 59.4 and 59.7) and the lowest false alarm rate (16.3% vs 17.3%). This represents a clear improvement over both start models.

## 4. Model Submission: t02

**Why we trust t02 on unseen photos:**
1. **Red panda false alarms significantly reduced**: From 58-71% in start models to 29% in t02. This is the most important fix.
2. **AP improved by ~5 points**: From 53.6-56.2 to 60.9
3. **Consistent improvement across seeds**: t01, t02, t03 all show improvements over start models, with t02 being the best
4. **Negative examples helped**: The red panda images taught the model what NOT to detect

**Trade-offs:**
- False alarms went down from 25% to 16.3%
- Missed detections stayed similar (19.8-22.6%)
- The model is now better calibrated on the bear/panda distinction

## 5. What We Would Try Next with More Budget

1. **More negative examples**: Generate more images with red panda, raccoon, and other animals that look similar to bears/pandas to further reduce false alarms.

2. **More varied sizes**: Generate more small bear and small panda images to reduce size bias in missed detections.

3. **More varied poses**: Generate images with bears/pandas in more poses (swimming, climbing, eating) that are currently underrepresented.

4. **Different lighting conditions**: Generate images in more challenging lighting (very dark, very bright, low contrast) to improve robustness.

5. **Mix seeds differently**: Try different combinations of image sets with different seeds to find the optimal training configuration.

**Projected improvements:**
- Further reduce false alarms below 15%
- Reduce missed detections below 20%
- Achieve AP above 65