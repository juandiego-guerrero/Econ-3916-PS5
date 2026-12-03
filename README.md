# Econ-3916-PS5
Problem Set 5

# Credit Default Prediction: Regularisation, Feature Importance, Model Comparison and Calibration

ECON 3916 · Applied Machine Learning for Economists

## Overview

This lab builds and audits credit-default classifiers on **simulated lending data** with ~7% default prevalence and 9 features: 5 with a true effect and 4 pure noise. Because the data are simulated, the ground truth is known. That lets us check whether each method finds the real signal or is fooled by chance patterns.

The lab covers four questions a model-risk reviewer would ask before production:

1. Does regularisation remove the noise features? (LASSO vs Ridge)
2. Which features does the model actually rely on? (MDI vs permutation importance)
3. Is the random forest significantly better than the penalised logit? (McNemar's test)
4. Are the predicted probabilities trustworthy enough to set a cost-based threshold? (Calibration)

## Requirements

- Python 3, run in Google Colab
- `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`

Run the notebook cells in order. Later sections reuse `y_test`, the prediction arrays and `y_prob` from earlier steps.

## 1. Penalised Logistic Regression (LASSO vs Ridge)

**Method.** Plain, L1 (LASSO) and L2 (Ridge) logistic regressions, with the penalty chosen by cross-validated log-loss. The CV-best C is compared with the stricter 1-SE rule.

**Results.**
- At the CV-selected C = 2.03 (a light penalty), LASSO zeroed **none** of the 9 features. All 4 noise features survived, and `noise_normal` (0.12) outweighed the real `loan_amount` (0.07). The CV curve is flat across C, and with only ~460 training defaults, noise fits chance patterns.
- Under the **1-SE rule** (C = 0.020), LASSO zeroed all 4 noise features but also dropped `loan_amount`, a weak effect that overlaps with income.
- Test performance is nearly identical across all three models: ROC AUC 0.813, PR AUC ≈ 0.29. At the 0.5 cut-off, all three only match the null model's 93.4% accuracy.

**Why Ridge shrinks but doesn't zero.** The L2 penalty's marginal cost (2λβ) vanishes as β → 0. The L1 penalty's marginal cost is a constant λ, so weak features land exactly at zero.

**When to use each.** Use LASSO when many features are likely irrelevant and a sparse, explainable model is needed. Use Ridge when features are correlated or most carry signal, because it is more stable across samples.

## 2. Feature Importance: MDI vs Permutation

**Method.** Random forest importance measured two ways: impurity-based (MDI, on training data) and permutation importance, measured as the drop in **test-set PR AUC** when a feature is shuffled. Accuracy is not used, because at 7% prevalence it barely moves.

**Results.**

| Feature | MDI | MDI rank | Permutation (ΔPR AUC) | Perm. rank |
|---|---|---|---|---|
| `application_id_score` (noise) | 0.101 | 6th | 0.008 ± 0.007 | ≈ 0 |
| `prior_delinquencies` (real) | 0.040 | 7th | 0.046 | 2nd |
| `noise_normal` (noise) | — | — | 0.023 ± 0.009 | — |

- **MDI inflates high-cardinality features.** A continuous feature offers thousands of split points and can almost always find one that separates a few training defaults by chance. A 0–4 count offers few splits, so it is under-credited.
- **Permutation importance has limits too.** `noise_normal` has no true effect but shows non-zero importance. With only 198 test defaults, chance correlations carry into the test set. Permutation importance measures what the model *uses* in this sample, not what is true in the population.

## 3. Importance Is Not Effect

`loan_amount` is the one lever the lender controls: it can counter-offer a smaller loan instead of declining. Its importance score cannot say whether that works.

- **Income is a confounder.** It raises loan size and lowers default risk at the same time.
- In real data, underwriters already shrank loans for applicants they judged risky, so the observed loan–default link partly reflects past decisions.
- The models disagree on the feature: forest permutation importance ≈ 0, LASSO kept a small positive coefficient, and the 1-SE rule dropped it.

**Recommendation.** Use the model to rank and price applicants. Estimating the causal effect of loan size needs an experiment, such as randomised counter-offer sizes, or a causal design holding income and the underwriter's risk assessment fixed.

## 4. Model Comparison: McNemar's Test

**Method.** Both models are scored on the same test rows, so their errors are paired. McNemar's test uses only the discordant pairs, the rows where exactly one model is correct. It reports exact binomial p-values (one-sided and two-sided) and the continuity-corrected chi-square p-value.

**Assumptions.** Same test rows in the same order. Rows independent of each other. Under the null, each model is equally likely to be the correct one on a disagreement. The test compares accuracy at the chosen threshold only. It says nothing about ranking, calibration or unequal error costs.

**Result.** Forest accuracy [X] vs penalised logit [Y]; McNemar exact p = [p].

**Caveat.** At ~7% prevalence, accuracy mostly rewards predicting "no default." This test alone should not decide which model goes into production. PR AUC on probabilities and cost-weighted errors matter more.

## 5. Calibration

**Method.**
- Reliability diagram with **equal-count (quantile) bins** and **95% Wilson intervals**, so the sparse high-PD region does not produce misleading points. A log-scale histogram shows where predictions sit.
- Brier score with Murphy decomposition: Brier ≈ Reliability − Resolution + Uncertainty, plus Brier skill score.
- **Platt scaling** (logistic fit on log-odds) and **isotonic regression**, **cross-fitted** with 5 stratified folds so no calibrator is evaluated on data it was fitted to.

**Why calibration matters.** AUC depends only on the order of scores and is unchanged by any monotone transformation. The cost-optimal rule, decline if p > c_FP / (c_FP + c_FN), treats p as a true probability. A model can rank well and still place this threshold in the wrong spot.

**Result.** Raw Brier [ ], Platt [ ], Isotonic [ ]. Calibration near the decision threshold is
