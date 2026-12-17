# Splits and metrics

**Why it matters:** the same model can look excellent or useless depending on the split and the metric. Most production surprises come from measuring on the wrong data or with the wrong number.

## Three splits, three jobs
| Split | Job | How often |
|---|---|---|
| train | fit weights and preprocessing | every step |
| validation | choose: hyperparameters, early stopping, threshold, temperature | many times |
| test | report the final number | once |

Every decision made by looking at the test set makes the test score optimistic.

## Cross-validation
- With little data, one split is noisy. **k-fold** cross-validation trains k models and reports mean ± spread.
- **`StratifiedKFold`** keeps class proportions in every fold.
- **`GroupKFold`** keeps all rows of one group (patient, user) in the same fold.
- **`TimeSeriesSplit`** for time-ordered data.
- Refit preprocessing **inside** each fold.

## Classification metrics
| Metric | Answers | Note |
|---|---|---|
| accuracy | how often right | misleading with imbalance |
| precision | of the flagged, how many are real | false alarms |
| recall | of the real positives, how many found | misses |
| F1 | harmonic mean of precision and recall | one threshold |
| ROC-AUC | does a positive outrank a negative? | threshold-free; optimistic with rare positives |
| PR-AUC (average precision) | precision across recall levels | threshold-free; baseline = positive rate |

With 5% positives, predicting "always negative" gives **95% accuracy** and 0 recall. **Balanced accuracy** (mean recall per class) avoids that inflation.

Multi-class: **macro** averages treat classes equally; **micro/weighted** let frequent classes dominate.

## Regression metrics
- **MAE:** in the target's units, robust.
- **RMSE:** punishes large errors more.
- **R²:** compared with always predicting the mean.
- **MAPE:** explodes when targets are near zero.

## Computing them right
- **Accumulate predictions over the whole set, then compute.** The mean of per-batch F1 or AUC isn't the F1 or AUC of the set. `torchmetrics` accumulates (and syncs across DDP ranks).
- **Report variance** over seeds or folds before believing a small gain.
- **Compare with a baseline:** majority class, mean, seasonal naive.

## Exam traps
- Tuning on test, even "just the threshold".
- 95% accuracy on 5% positives can mean the model does nothing.
- Averaging metrics per batch.
- Preprocessing fit once on all data before cross-validation.

## Recap
- Train fits, validation chooses, test reports once.
- Rare positives: recall, precision, F1, PR-AUC; not accuracy.
- Accumulate over the set; report spread; beat a baseline.
