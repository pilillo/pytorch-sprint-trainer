# Time series and sequence models

**Why it matters:** forecasting is everywhere (demand, load, sensors), and it has its own way to cheat by accident: training on the future.

<div class="dia"><svg viewBox="0 0 640 150" role="img" aria-label="A time axis split into train, validation and test in order. A window takes the last L steps as input and the next H steps as the target."><rect class="g" x="20" y="30" width="380" height="34"/><text x="170" y="52">train (past)</text><rect class="y" x="400" y="30" width="110" height="34"/><text x="430" y="52" class="ty">val</text><rect class="r" x="510" y="30" width="110" height="34"/><text x="545" y="52">test</text><rect class="o" x="200" y="85" width="140" height="30"/><text x="215" y="105" class="m">lookback L</text><rect class="b" x="340" y="85" width="50" height="30"/><text x="347" y="105">H</text><text x="20" y="140" class="m">time →  split by time; shuffle windows only inside train</text></svg></div>

## Windows and splits
- A sample is a **window**: the last `L` steps as input, the next `H` steps as target. Predicting all `H` at once ("direct") avoids compounding errors from feeding predictions back.
- **Split by time:** train on the past, validate and test on the future. A random split leaks future information into training. `TimeSeriesSplit` does time-ordered cross-validation: each fold trains on earlier data and tests on the next block.
- Shuffling windows **inside** the training period is fine.
- Normalize with **train** statistics only.
- **Trends move the level out of the training range.** Normalize each window by its own mean: subtract it from the input, add it back to the forecast. In the PyTorch Starter run, an LSTM without this looked fine on validation but did worse than seasonal naive on the later test period; with it, it halved the naive error.

## Baselines first
- **Seasonal naive:** "same as yesterday" (or last week). Every model must beat it.
- **`Linear(L, H)`** on the window: surprisingly strong.

## Conv1d
`nn.Conv1d` expects `(N, C, L)`: channels **before** time, like images. A univariate series of shape `(B, T)` becomes `x.unsqueeze(1)`.

## RNNs: LSTM and GRU
- With `batch_first=True`, input is `(B, T, F)` and `output` is `(B, T, H)`.
- **`batch_first` doesn't apply to the hidden and cell states:** `h_n` is `(num_layers, B, H)` (× 2 if bidirectional). Take `h_n[-1]` for the last layer's final state.
- **Clip gradients** with `clip_grad_norm_`: RNNs are prone to exploding gradients.

## Variable-length sequences
1. `pad_sequence(seqs, batch_first=True)` pads them into one tensor.
2. `pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)` tells the RNN each real length. `enforce_sorted=True` (the default) requires sorting by decreasing length.
3. Without packing, short sequences also read their padding and their final hidden state is wrong.

## Exam traps
- A random train/test split on time series inflates scores.
- `h_n` is never batch-first.
- `Conv1d` wants channels before time; `LSTM(batch_first=True)` wants time before features.
- A model that doesn't beat seasonal naive isn't forecasting.
- Good validation on a trending series doesn't guarantee a good later test period.

## Recap
- Windows (L → H), time-ordered splits, train-only normalization.
- Seasonal naive and `Linear` are the baselines.
- Pack padded sequences; clip RNN gradients.
