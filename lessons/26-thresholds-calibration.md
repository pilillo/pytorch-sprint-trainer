# Imbalance, thresholds and calibration

**Why it matters:** a classifier outputs scores; a product needs decisions and trustworthy probabilities. The threshold and the calibration are separate knobs from the model itself.

<div class="dia"><svg viewBox="0 0 640 160" role="img" aria-label="Reliability diagram: predicted confidence on the x axis, observed accuracy on the y axis. A calibrated model follows the diagonal; an overconfident model's curve lies below it."><line class="ln" x1="60" y1="140" x2="300" y2="140"/><line class="ln" x1="60" y1="140" x2="60" y2="20"/><line class="ln" x1="60" y1="140" x2="300" y2="20"/><text x="310" y="30" class="m">calibrated: diagonal</text><polyline class="ln" points="60,140 120,135 180,118 240,95 300,65" fill="none"/><text x="310" y="70" class="m">overconfident: below it</text><text x="120" y="158" class="m">confidence →</text><text x="5" y="80" class="m">acc</text></svg></div>

## Thresholds
`p > 0.5` is a convention. Choose the threshold **on validation** for your goal: maximum F1, recall ≥ 90%, or a cost ratio between false positives and false negatives. Threshold-free metrics (ROC-AUC, PR-AUC) don't change when you move it.

## Handling imbalance
- **Class weights:** `CrossEntropyLoss(weight=...)`, or `BCEWithLogitsLoss(pos_weight=n_neg / n_pos)` for binary.
- **Resampling:** `WeightedRandomSampler` oversamples the rare class.
- **Focal loss:** down-weights easy, confident examples.
- All of these push the rare class's scores up, so the predicted probabilities no longer match real frequencies. Often, a plain model with a **tuned threshold** gets most of the recall/F1 gain.
- Initialize the output bias to `log(p / (1 - p))` so training starts at the base rate.

## Calibration
A calibrated model that says 80% is right 80% of the time. Modern nets trained long without regularization are usually **overconfident**.
- **Measure:** a reliability diagram (calibration curve), **ECE** (gap between confidence and accuracy, averaged over confidence bins, weighted by bin size), NLL / log-loss.
- **Temperature scaling:** learn one scalar `T > 0` that minimizes the NLL of `softmax(logits / T)` on **validation** logits.
  - `T > 1` softens overconfident probabilities.
  - Dividing all logits by the same `T` doesn't move the maximum, so **accuracy and the predicted classes are unchanged**.
- scikit-learn also offers sigmoid (Platt) and isotonic calibration.

## Practical wrinkle
Fitting `T` needs autograd through the saved logits: compute them under `torch.no_grad()`, not `inference_mode()`, whose tensors can't be used in autograd later.

## Exam traps
- Picking the threshold on test.
- `pos_weight` improves recall at 0.5 but inflates probabilities.
- Temperature scaling can't change accuracy.
- Calibrating on the training set (the model is most overconfident there; use validation).

## Recap
- Threshold on validation, for the business goal.
- Class weights and resampling trade calibration for recall.
- Temperature scaling: one scalar on val logits; probabilities fixed, predictions unchanged.
