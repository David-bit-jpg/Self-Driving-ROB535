# A day-trained IR teacher labels the night: day-to-night person instance segmentation (course research project)

Data: MFNet. Day training images have RGB + IR + person mask labels; night training images have no labels; the test uses RGB only.
Model: torchvision Mask R-CNN R50-FPN (COCO init). Every experiment uses the same training recipe and number of iterations and keeps the last epoch; no model selection.
Metric: night test mask AP (COCO AP@[.5:.95]), mean ± std over 3 seeds unless the table gives fewer seeds.

## 1. Main results

| Method | Night mask AP | Night box AP | Day mask AP |
|---|---|---|---|
| Baseline: day RGB only | 9.7 ± 0.3 | 13.6 | 33.3 |
| Best without night IR: relit teacher + relabel at score 0.5 (Sec. 3.1) | 12.4 ± 0.3 | 17.8 | 33.6 |
| **Main method: IR teacher labels the night (score ≥ 0.5), RGB student** | **16.4 ± 0.2** | **24.4** | 34.3 |
| Check: score ≥ 0.85 (label-free rule, Sec. 5) | 15.7 ± 0.6 | 24.2 | 34.2 |
| Check: score ≥ 0.85 + ignore band | 15.9 ± 0.1 | 24.3 | 34.4 |
| Reference: RGB trained on real night labels (1 seed) | 15.6 | 25.6 | 35.0 |

- The main method beats the baseline by +6.8 (per seed +6.7, +6.8, +6.7) and the best result without night IR by +4.05 (per seed +3.7, +3.9, +4.6).
- Night AP50 rises from 24.6 to 48.3; small-object AP from 3.6 to 7.2.
- Setting B: the night training images were recorded with IR as well, but carry no human label; the test uses RGB only. This matches a data-collection car with a thermal camera and production cars with RGB cameras only.

## 2. The method

1. **A cross-time IR teacher.** An IR Mask R-CNN trained on day labels only. It learns by day and is used by night; the night needs no human label.
   - It scores 36.6 ± 0.5 AP at night, higher than its own 24.5 by day (Fig. 5b). Under the same conditions the RGB model falls from 33.3 by day to 9.7 at night.
2. **One-shot IR relabeling.** The teacher labels the night images once, offline. A detection with score ≥ 0.5 becomes a pseudo label.
   0.5 is the common default score cut of detectors, fixed before any run. 1127 pseudo labels, precision 0.80, recall 0.82; the RGB teacher's recall is 0.19.
3. A plain RGB Mask R-CNN student trains on day labels plus night pseudo labels with the standard losses. Only the student runs at test time.

Analysis contributions: why IR feature distillation fails and IR relabeling works (Sec. 4, Fig. 4, Fig. 5a); a recipe without night IR with full one-factor controls (Sec. 3.1).

Closest work: Bouzoulas et al. 2025 (arXiv 2507.02513) also uses IR to label night RGB and must be cited.
- Our differences: instance segmentation; an IR teacher trained on day labels only; a controlled comparison with the failed distillation route.

## 3. One-factor controls (paired differences on the same seed, night mask AP)

### 3.1 Original setting, no night IR

| Comparison | Only change | Mean | Per seed |
|---|---|---|---|
| relit teacher (0.7) − RGB teacher (0.7) | teacher trained with relighting | +1.16 | +1.0, +1.7, +0.8 |
| threshold 0.5 − threshold 0.7 | pseudo-label threshold | +0.45 | +0.5, +0.6, +0.2 |
| student not relit − student relit | relit images for the student | +0.05 | +0.3, −0.3, +0.1 |

### 3.2 Setting B

These controls were run before the threshold check, against the score-0.5 version (`st_irlabel`).

| Comparison | Mean | Per seed | Reason |
|---|---|---|---|
| + RGB-teacher labels for missed people | −0.21 | −0.3, +0.2, −0.6 | most additions are wrong; precision drops from 0.80 to 0.73 |
| + paired night feature distillation | −0.08 | −0.2, 0.0, 0.0 | the information is not in the night RGB |
| 3 IR teachers × mirror vote (seed ensemble) | −0.37 | −0.4, −0.3, −0.5 | precision rises to 0.85, but labels are no longer the bottleneck |

## 4. Why it fails / why it works

- **Night RGB does not show the people**: the night training set has 1100 people.
  - The RGB teacher finds 19% at score 0.5, and 3% of the people below 300 pixels.
  - The IR teacher finds 81% on night IR, and 66% of the small people (Fig. 5a).
  - 62% of the people are visible only in IR.
- **IR feature distillation (original setting) fails**: whole image, person-weighted and inside-box variants score 0.7, 0.9 and 0.2 below no distillation. The network does learn to imitate IR features (feature loss 1.02 → 0.29), but at night that information is not in the RGB image.
- **Thermal checks / IR voting fail**: they can only delete pseudo labels, and mostly delete real people; a deleted person becomes a background negative for the student (8.4 with the check, 11.0 without).
- **A lower threshold or voting only redistributes existing detections**: recall is the bottleneck. Voting averages scores, which acts like a higher threshold; recall drops from 0.19 to 0.17.
- **IR relabeling works**: people visible only in IR become RGB training labels, so the student sees many small night people for the first time.
- **Setting B tops out near 16**: better labels (voting precision 0.85) no longer help. RGB trained on real night labels reaches only 15.6, so the remaining limit is the RGB image itself.
- **2× test-time upscaling**: recall drops from 0.195 to 0.085; the model was trained at the 640 scale only.

## 5. Score threshold: sensitivity check

The main method uses 0.5, the common default score cut of detectors, fixed before any run and never tuned.
`analysis/threshold_check.py` asks what a label-free rule would choose:
(a) on the day validation images (day labels, IR input), the threshold with the best F1 of the IR teacher's masks;
(b) on the unlabeled night training images, the Otsu cut of the IR teacher's score histogram.
Results (`results/threshold_check.json`, `figures/threshold_check.png`):
- (a) day validation (205 images, 504 people): F1 is flat, 0.640 at 0.5 and 0.667 at the maximum 0.85 (0.62 to 0.67 over 0.3 to 0.95).
- (b) night training (374 images, 1584 detections): Otsu cut 0.59.

We retrained the method at 0.85 (`st_irlabel_t85`, 3 seeds): 15.7 ± 0.6.
We also tried an ignore band at 0.85 (`st_irlabel_band`): detections below the cut are neither labels nor background; 15.9 ± 0.1.
- Every variant stays about +6 over the baseline, so the method is not sensitive to the cut.
- Pseudo labels: 943 at 0.85 (precision 0.86, recall 0.74) against 1127 at 0.5 (precision 0.80, recall 0.82).
  Higher precision with lower recall gives a lower AP. This agrees with Sec. 4: recall is the bottleneck.

## 6. Extensions that did not help

All four keep the main recipe and change one part; 3 seeds each, paired with the main method on the same seed (night mask AP, `results/table.md`).

| Change | Night mask AP | vs main, per seed | Pseudo labels (precision / recall) |
|---|---|---|---|
| Ignore band at 0.5 (`st_irlabel_band05`) | 16.3 ± 0.2 | −0.12 (+0.1, −0.1, −0.3) | 1127 (0.80 / 0.82) |
| Second round: IR teacher retrained on day labels + its own night labels (`st_irlabel_r2`) | 16.5 ± 0.5 | +0.05 (+0.0, +0.8, −0.7) | 1214 (0.78 / 0.86) |
| Pseudo labels weighted by the teacher score in the student losses (`st_irlabel_w`) | 16.4 ± 0.3 | +0.02 (−0.0, −0.0, +0.1) | 1127 (0.80 / 0.82) |
| RGB+IR fusion teacher labels the night (`fuse_teacher`, `st_fuselabel`) | 16.1 ± 0.3 | −0.29 (−0.1, −0.4, −0.3) | 947 (0.83 / 0.72) |

- None is clearly above the main method, so the main method stays unchanged.
- The second round raises the teacher's own night mask AP (36.6 → 39.6) and the label recall (0.82 → 0.86), but the student does not follow. This again points to the RGB image as the limit.
- The fusion teacher is weaker at night than the IR-only teacher (night mask AP 32.6 against 36.6): with day training, it leans on RGB, which fails at night. Its labels have lower recall (0.72).

## 7. Layout

See README.md: src/ core code, tools/ data tools, analysis/ diagnostics and figures, scripts/ run scripts (main table: reproduce_main.sh), results/ per-experiment results, figures/ report figures, figures/poster/ poster figures.

Pseudo-label precision and recall are computed with the hidden night training labels for diagnosis only; they were never used for any choice. No hyperparameter was tuned on the test set.
