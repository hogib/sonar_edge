# M11 — Accuracy of Det-S: pre-registered plan (written 2026-11-29, before any code or run)

This plan fixes the candidates, every setting of each candidate, and the selection rule before any
of the runs exist. Nothing in it is changed after the first run; deviations are reported as such.

## 1. Why the procedure changes

The design of Det-S (input size, width, augmentation, segmentation-loss weights) was settled during
development on scores that included test data: first on one split (test fold 0, validation fold 1),
then on pooled cross-validated test results. A check on the validation folds alone, from the runs
already on disk (seed 0, mean per-fold mAP@0.5), gives:

| Configuration | MACs | Validation | Test | Decision taken on test scores |
|---|---|---|---|---|
| small @ 240x160 | 29 M | 59.1 | 56.4 | 360x240 better (agrees with validation) |
| small @ 360x240 (Det-S) | 78 M | 60.7 | 59.5 | shipped |
| small @ 480x320 | 139 M | 64.9 | 61.6 | "resolution saturates" (validation disagrees) |
| small48 @ 360x240 | 132 M | 64.6 | 57.7 | "no gain" (validation disagrees) |
| small_wide @ 360x240 (Det-W) | 204 M | 67.4 | 65.7 | accuracy reference |

From here on no choice is made on test data. Test scores are computed for every candidate but are
not looked at until all runs are finished and the selection below has been computed.

## 2. Protocol

Scene-grouped 5-fold CV (`splits/` as in the paper), test fold k, validation fold (k+1) mod 5,
seeds 0 1 2, best-validation epoch, Det-S recipe of the paper (AdamW wd 1e-4, one-cycle peak 2e-3
at 10 %, batch 16, 150 epochs, strong augmentation) unless a candidate states otherwise.
Metric: mAP@0.5, VOC all-point, 11 classes.

## 3. Candidates (all settings fixed here)

| ID | Candidate | Settings | MACs |
|---|---|---|---|
| C0 | Det-S baseline | existing runs `small_360_cv`, `small_360_s1_cv`, `small_360_s2_cv` | 78 M |
| C1 | EMA of weights | decay 0.999, updated every step from step 0 with the bias-corrected warm-up `d = min(0.999, (1+n)/(10+n))`; validation, test and checkpoint use the EMA weights | 78 M |
| C2 | Copy-paste + repeat-factor sampling | repeat-factor sampling (LVIS, threshold t = 0.1 on the fraction of training frames containing the class, frame factor = max over its classes of max(1, sqrt(t/f_c))); copy-paste: with p = 0.5 per training frame, paste 1 to 2 non-Wall objects drawn with the same repeat factors from other training frames of the same fold split, cut by their segmentation mask, at a random position inside the fan, with their box; no class is singled out by hand | 78 M |
| C3 | Distillation from Det-W | teacher = Det-W run of the same fold and seed (`small_wide_360_cv*`, trained on the same training folds); added loss 1.0 x MSE between student and teacher heatmap sigmoids over all cells, plus 0.1 x L1 between sizes at the ground-truth centres; training frames only | 78 M |
| C4 | Box loss | size regressed at every cell within the ground-truth Gaussian of radius r (TTFNet-style), weighted by the Gaussian value, normalised by the weight sum; plus GIoU loss weight 1.0 on the decoded boxes at those cells; L1 size weight stays 0.1 | 78 M |
| C5 | Higher resolution | small @ 480x320 (`--scale 1`), seeds 1 and 2 added to the existing seed 0 | 139 M |
| C6 | 48 channels | small48 @ 360x240, seeds 1 and 2 added to the existing seed 0 | 132 M |
| C7 | C1 + C2 + C3 + C4 | all four together, settings as above | 78 M |

Budget: a candidate must run at 15 frames/s on one Pi 4 core with headroom; all of C0-C7 do
(≤ 150 M MACs, about 40 ms estimated). Det-W is not a candidate and is not retuned.

## 4. Selection rule (per fold; nested)

1. Score of candidate c for outer fold k: mean over the three seeds of its best-epoch validation
   mAP on fold (k+1) mod 5.
2. For each k, the selected candidate is the one with the highest score; candidates within
   0.5 points of the best are tied, and among tied candidates the one with fewer MACs wins, then
   the lower ID.
3. **Reported accuracy of the procedure** (nested estimate): pooled test mAP over the five test
   folds, using for fold k the test predictions of the candidate selected for k, per seed;
   mean ± sd over seeds, and paired difference from C0 over the 15 fold-seed pairs.
4. **Model to deploy:** the candidate with the highest mean score over all five folds, with the
   same tie rule. Its accuracy is quoted as the nested estimate of step 3, not as its own test
   score.
5. Test results (pooled mAP, per-class AP, paired difference from C0) of every candidate are
   reported in full, whether selected or not.

## 5. After selection

If the deployed model differs from C0: int8 export, C runtime golden test (bit-exact), int8 mAP
over all folds, and Pi 4 / Pi 2 latency if its MACs differ from C0. The paper's Det-S numbers are
then replaced, and its Methods state the procedure of this plan.
