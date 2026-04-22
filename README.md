
## Hyperparameter Tuning & Nested Cross-Validation

---

## Part 1 Analysis — GridSearchCV

**`best_params_`:** `{'max_depth': 10, 'min_samples_split': 5, 'n_estimators': 200}`  
**`best_score_`:** `0.4899` (F1 @ threshold=0.35, inner CV mean)

`max_depth` is the dominant hyperparameter by a wide margin. The heatmap and marginal bar charts show F1 climbing sharply from **0.350 at depth=3** to **0.484 at depth=10** — a gain of +0.134 — while `n_estimators` contributes only +0.002 across its full range (50→200) and `min_samples_split` contributes +0.012 (2→10). The dataset's churn signal lives in moderately complex interactions that shallow trees simply cannot capture; depth=3 is a clear underfit.

Performance plateaus rather than peaks at depth=10: depth=20 scores 0.473 and depth=None scores 0.481, both below depth=10's 0.484 when marginalised. This plateau is narrow, not a broad flat region — the transition from underfitting to plateau is sharp, which means the grid search is genuinely informative rather than inconclusive. The model is most at risk of **underfitting**, not overfitting: random forests resist overfitting through bagging and feature subsampling, so deep trees are far less dangerous here than they would be for a single decision tree.

Expanding the grid along the depth axis is not warranted — the plateau is already reached at depth=10. The more informative directions to explore are **`max_features`** (`['sqrt', 'log2', 0.5]`) and **`min_samples_leaf`** (`[1, 2, 4]`), which control regularisation through feature subsampling and leaf-size constraints respectively. These parameters interact with depth in ways not captured by the current grid and could squeeze additional F1 from the plateau region.

---

## Part 2 Analysis — Nested Cross-Validation

### Nested CV Results

| Metric | Random Forest | Decision Tree |
|---|---|---|
| Inner `best_score_` (mean over 5 folds) | 0.4893 | 0.4366 |
| Outer nested CV score (mean over 5 folds) | 0.4806 | 0.4393 |
| **Gap = inner − outer (selection bias)** | **+0.0087** | **−0.0027** |

### Paragraph 1 — Which model shows a larger gap and why?

The Random Forest shows the larger positive gap (+0.0087) while the Decision Tree produces a slightly negative gap (−0.0027). At first glance this seems to contradict the expectation that high-variance models exhibit more selection bias — but the per-fold data tell the real story. The Decision Tree's gap is not consistently negative; it swings between −0.0231 (Fold 4) and +0.0442 (Fold 2), a range of 0.067. The Random Forest's folds swing between −0.0138 and +0.0359, a range of 0.050. On average, the Decision Tree's outer scores are *higher* than its inner scores because the inner CV on small folds happens to select conservative, regularised trees (depth=3 or depth=5) that generalise well to the outer fold by coincidence — not because the estimator is stable. The high fold-to-fold variance in both the inner and outer scores for the Decision Tree (visible in the boxplot: interquartile range ≈ 0.03 vs the Random Forest's ≈ 0.01) is itself evidence of high variance. The Random Forest's inner scores are tightly clustered around 0.489 precisely because bagging and random feature subsampling smooth out sampling noise — but that same stability means the inner CV reliably overestimates performance when a lucky fold inflates the inner score (Fold 2: gap = +0.036). In short: the Random Forest has a larger *mean* gap, but the Decision Tree has larger *variance* in its gap, which is the more fundamental symptom of high model variance.

### Paragraph 2 — Is `best_score_` from Part 1 trustworthy? Connection to held-out test sets.

For the **Random Forest**, the Part 1 `best_score_` is 0.4899 and the nested CV outer mean is 0.4806 — a gap of **+0.0087**, or less than 1 percentage point. This is a small, acceptable bias; the GridSearchCV estimate is a mildly optimistic but practically reasonable proxy for true generalisation performance. For the **Decision Tree**, the gap is **−0.0027** — nominally negative, meaning the inner CV *underestimates* outer performance in aggregate on this dataset, though the high fold-to-fold variance means this could easily flip positive on a different random split. Neither gap is alarming in absolute terms here, but the Decision Tree's instability makes its inner `best_score_` far less trustworthy as a single-number estimate.

This mirrors exactly the Module 5 Week A principle about held-out test sets: **any data that informed a decision cannot also honestly evaluate that decision**. In Week A, the rule was that the test set must never be touched during training or threshold selection. Here, the same principle applies one level up — the data used inside `GridSearchCV` to *select* hyperparameters cannot also *evaluate* those hyperparameters without producing an optimistically biased score. Nested CV is the structural solution: the outer folds are completely invisible to the inner grid search, so they remain honest evaluators of the entire tuning pipeline as a black box, just as the held-out test set remained an honest evaluator of the entire modelling pipeline. The outer fold is to hyperparameter selection what the test set is to model training.
