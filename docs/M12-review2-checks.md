# M12: review-2 checks (pre-registered 2026-11-29, before any run)

The second internal review (`paper/review/internal_review_2.md`, M1 and M4) asked for two experiments.
This file fixes their design and the reading of their results before the first run. Code is in
`src/sonar_edge/m12.py`, results go to `bench/m12/`, and all runs are on udap2.

## 1. Grouping sensitivity

**Loose grouping.** Two frames are linked when the box-layout match (`stats.layout_match`, IoU 0.5,
Wall ignored) is at least **0.6** in both directions. The strict grouping uses 1.0. Single-linkage
components form the scenes, which go to 5 folds with the same balanced greedy procedure. The result
is `splits/scene_folds_loose_v1.json`.

**Why 0.6 and not 0.5:**
- Frames have 1 to 5 boxes, so the match fraction takes only a few values. 0.8 gives the same scenes
  as 1.0, and 0.75 and 0.67 merge 10 scenes.
- 0.6 merges 31 scenes: 160 instead of 191 scenes, largest 217 frames, fold sizes 442/378/376/420/252.
- 0.5 chains 996 of the 1,868 frames into one scene (folds 996/272/263/274/63), which is no longer a
  usable 5-fold cross-validation.
- Details are in `bench/m12/grouping.json`.

**Residual similarity.** Measured before training: the share of test frames that have a training-fold
frame with thumbnail correlation > 0.95 is 49.2% under the strict grouping and 48.8% under the loose
one.

**Runs** (env `SONAR_EDGE_SPLIT=splits/scene_folds_loose_v1.json`, seeds 0, 1, 2, fold k test, k+1
validation):
- Det-S, original recipe: `run_cv.sh loose_small_360_s{s}_cv small 4/3 150 strong s`.
- Det-W, original recipe: `run_cv.sh loose_small_wide_360_s{s}_cv small_wide 4/3 150 strong s`.
- Optional, only if the Ultralytics environment (8.4.216) can be set up on udap2: pretrained
  YOLOv8n, `yolo_run.py --init pretrained --epochs 60`, prefix `loose_yolo`.

**Reported:**
- pooled mAP@0.5 (mean ± sd over seeds) under both groupings, for each model;
- paired per-fold Δ (Det-W − Det-S, YOLOv8n − Det-S) under both groupings.

**Reading, fixed now:**
- **Level.** If the pooled mAP of a model under the loose grouping is more than 5 points lower than
  under the strict one, the paper's statement that the strict scene folds "remove most of the
  overlap" is weakened. The paper then has to report the loose-grouping numbers as a sensitivity
  result and say that its accuracies may still be optimistic by that amount. Within ±5 points, the
  paper states that a looser grouping did not change the accuracy materially.
- **Ranking.** If the order Det-S < Det-W (< YOLOv8n) changes, the comparison statements must be
  qualified. If the paired gaps change by less than their own standard deviation, the paper states
  that the comparison is robust to the grouping.

## 2. Refined Det-W

**Recipe.** Det-W (`small_wide` at 4/3) trained with the deployed refinements except distillation,
since Det-W was the teacher: `--ema --copy-paste --rfs --box-loss ttf`. Current scene folds, seeds
0, 1, 2. Run names `m12_detw_ref_s{s}_cv`.

**Reported:**
- pooled mAP fp32 and int8, mAP@[0.5:0.95];
- paired Δ against the original Det-W, against the refined Det-S (nested estimate,
  `bench/m11/report.json`) and against C7;
- classification and microplastic task at the validation-chosen threshold (review_b B1 rule);
- BCa bootstrap interval (191 scenes, 2,000 resamples) of the difference to the refined Det-S.

**Reading, fixed now.** The paper says that "the comparison favours Det-S by the gain of its
refinement".
- If the refined Det-W gains at least as much over the original Det-W as Det-S did (+3.4 pooled),
  the paper reports the refined Det-W and the width comparison is made between refined models.
- If it gains less, the paper reports that the refinements helped the narrow network more.
- Either way the refined Det-W is reported. It is not a selection, so it has no nested estimate.

## Results (2026-11-30)

Runs on udap2, 4 chains in parallel, about 12 to 13 h wall clock. Scoring: `src/sonar_edge/m12.py`.
A dry run reproduces the paper's original-recipe numbers on the strict folds: 52.6 / 56.9 / 62.8,
with paired differences +4.5 (13) and +9.3 (15).

### 1. Grouping sensitivity (`bench/m12/loose.json`)

Pooled mAP@0.5, mean ± sd over 3 seeds:

| Model | Strict folds | Loose folds (0.6) | Change |
|---|---|---|---|
| Det-S, original recipe | 52.6 ± 1.9 | 50.2 ± 2.5 | −2.4 |
| Det-W, original recipe | 56.9 ± 2.7 | 53.6 ± 0.7 | −3.3 |
| YOLOv8n, pretrained | 62.8 ± 1.8 | 69.2 ± 4.7 | +6.4 |

Paired per-fold differences against Det-S on the same folds (wins in parentheses):

| | Strict | Loose |
|---|---|---|
| Det-W | +4.5 ± 3.6 (13) | +2.7 ± 5.9 (9) |
| YOLOv8n | +9.3 ± 2.5 (15) | +13.1 ± 9.0 (15) |

Reading against the pre-registered criteria:

- **Level.** Det-S and Det-W lie within the ±5-point band, so the looser grouping did not change
  their accuracy materially.
- **YOLOv8n rose.** It rose by 6.4 points, a direction the criteria did not anticipate: they
  covered only a drop of more than 5 points. The rise is not a sign of leakage. The residual
  similarity is unchanged (48.8% against 49.2% of test frames with a training frame above 0.95),
  and the loose folds are composed differently; for example, only 128 of the 420 frames of loose
  fold 3 are in strict fold 3. Fold composition alone therefore moves a model by several points.
- **Ranking.** Det-S < Det-W < YOLOv8n is unchanged. Both paired gaps moved by less than their own
  standard deviation, so the comparison is robust to the grouping in the pre-registered sense.

### 2. Refined Det-W (`bench/m12/refined.json`)

Det-W with EMA, copy-paste and repeat-factor sampling, and the TTF box loss (no distillation),
scene folds, 3 seeds:

**mAP**
- pooled 63.5 ± 1.1, int8 64.2;
- mAP@0.75 32.5, mAP@[0.5:0.95] 34.2, debris-only 61.2;
- per-fold seed means 69.1 / 76.3 / 57.8 / 57.4 / 73.7.

**Paired per-fold differences**

| Against | Difference | Wins |
|---|---|---|
| Original Det-W | +3.5 ± 4.8 | 11 |
| Refined Det-S, nested | +5.5 ± 3.9 | 15 |
| C7 | +4.0 ± 3.4 | 14 |

- Pooled difference to the refined Det-S: +7.5, BCa 95% interval +3.2 to +12.8.
- The refined Det-W gained +6.6 pooled over the original Det-W. That is at least the +3.4 of
  Det-S, so by the pre-registered reading the paper reports the refined Det-W and compares the
  refined models.

**Classification and microplastic task** at the validation threshold (int8 simulation):

| Metric | Value |
|---|---|
| Accuracy | 67.0 ± 1.4 |
| Macro F1 | 70.8 |
| Missed | 28.9% |
| False positives per frame | 0.53 |
| Microplastic F1 | 88.0 ± 1.5 (R 79.2, P 99.1) |
| Two-class accuracy | 63.0 |
| Other-debris recall | 49.4 |

**Caveat.** The refinement recipe is that of the selected Det-S candidate, chosen on Det-S's
validation scores. For Det-W it is a single fixed recipe: no selection among Det-W variants took
place, so it has no nested estimate.
