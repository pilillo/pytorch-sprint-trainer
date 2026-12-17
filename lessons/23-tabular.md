# Tabular data: embeddings, preprocessing and the tree baseline

**Why it matters:** most business data is tables. A neural net can model them, but gradient-boosted trees are the baseline to beat, and leaky preprocessing is the usual reason a table model looks better than it is.

<div class="dia"><svg viewBox="0 0 640 170" role="img" aria-label="A tabular network: each categorical column goes through its own embedding; numeric columns are standardized; everything is concatenated and fed to an MLP that outputs a logit."><rect class="b" x="20" y="20" width="150" height="34"/><text x="30" y="42">job → id → Embedding</text><rect class="b" x="20" y="62" width="150" height="34"/><text x="30" y="84">country → id → Embedding</text><rect class="g" x="20" y="104" width="150" height="34"/><text x="30" y="126">age, hours → standardize</text><rect class="y" x="230" y="55" width="110" height="50"/><text x="250" y="85" class="ty">concat</text><rect class="b" x="400" y="55" width="110" height="50"/><text x="425" y="85">MLP</text><rect class="f" x="560" y="60" width="60" height="40"/><text x="568" y="85" class="m">logit</text><line class="ln" x1="170" y1="37" x2="230" y2="70"/><line class="ln" x1="170" y1="79" x2="230" y2="80"/><line class="ln" x1="170" y1="121" x2="230" y2="92"/><line class="ln" x1="340" y1="80" x2="400" y2="80"/><line class="ln" x1="510" y1="80" x2="560" y2="80"/></svg></div>

## Preprocess on train only
Split **first**. Then fit every preprocessing step on the training rows only, and apply it unchanged to val and test:
- **Numeric columns:** standardize with the train mean and std; fill missing values with the train median (optionally add a "was missing" flag).
- **Categorical columns:** map values to integer ids using the train vocabulary, and **reserve 0 for unknown/missing**. A value that only appears in test then maps to 0 instead of raising a `KeyError` or an index error.

Fitting scalers or vocabularies on all the data leaks validation information into training.

## Embeddings for categories
Each categorical column gets its own `nn.Embedding(n_values + 1, dim)` (the +1 is for the unknown id 0).
- A rule of thumb for the size: `min(32, (n + 1) // 2)`. Small vocabularies need few dimensions.
- One-hot encoding also works for small vocabularies, but it explodes for thousands of values (zip codes, product ids). Embeddings stay small and learn similarities.
- `padding_idx=0` keeps id 0's vector fixed at zero (it gets no gradient), if you want unknowns to contribute nothing.

## The model
Concatenate all embeddings with the numeric features, then an MLP: `Linear → BatchNorm1d → ReLU → Dropout`, repeated, and a final `Linear` to one logit (binary) or C logits (classes). Return shape `(B,)` for a `(B,)` target: `.squeeze(-1)`.

## The baseline: gradient-boosted trees
Before training a net, fit `HistGradientBoostingClassifier` (scikit-learn), XGBoost or LightGBM:
- No scaling needed, native support for missing values (NaNs) and for categorical features.
- On medium-size tables they usually match or beat an MLP, with less tuning.

Use a neural net when you have lots of rows, inputs that mix tables with text or images, or want embeddings to reuse elsewhere.

## Exam traps
- A scaler or vocabulary fit before the split is leakage.
- Unseen categories need a reserved id; an index ≥ the embedding size is a device-side assert on GPU.
- A `(B, 1)` output against a `(B,)` target broadcasts silently.
- Accuracy on an imbalanced table hides a model that never predicts the minority class.

## Recap
- Split, then fit preprocessing on train; 0 = unknown.
- One embedding per categorical column, concat with numerics, MLP.
- Always compare with gradient-boosted trees.
