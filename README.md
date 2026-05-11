# Credit Risk Prediction System

> A binary classification system to predict loan default risk within a 2-year horizon using real-world borrower financial profiles — with a rigorous comparison of XGBoost and LightGBM across class imbalance, probability estimation, and generalization stability.

**Stack:** Python · XGBoost · LightGBM · Scikit-learn · Pandas · Matplotlib · Seaborn

---

## Overview

This project builds a production-style credit risk model on the Give Me Some Credit dataset. The core objective is predicting whether a borrower will experience serious financial delinquency (90+ days past due) within 2 years — a binary classification problem with real consequences for false positives and false negatives.

The notebook goes beyond model-fitting: it walks through gradient boosting from first principles (log-odds, pseudo-residuals, Similarity Score, Gain), then benchmarks XGBoost against LightGBM with a focus on the tradeoffs that matter in financial risk settings — recall vs. precision, class imbalance handling, and generalization stability.

---

## Dataset

**Source:** [Kaggle — Credit Risk Benchmark Dataset](https://www.kaggle.com/datasets/adilshamim8/credit-risk-benchmark-dataset)

| Feature | Description |
|---|---|
| `rev_util` | Revolving utilization of unsecured lines |
| `age` | Borrower age (years) |
| `late_30_59` | Times 30–59 days past due (last 2 years) |
| `debt_ratio` | Monthly debt payments / monthly income |
| `monthly_inc` | Monthly income |
| `open_credit` | Open credit lines and loans |
| `late_90` | Times 90+ days past due |
| `real_estate` | Real estate loans or lines |
| `late_60_89` | Times 60–89 days past due (last 2 years) |
| `dependents` | Number of dependents |
| `dlq_2yrs` | **Target** — serious delinquency in last 2 years |

The dataset is class-imbalanced (~7% default rate), which directly shapes modeling decisions around `scale_pos_weight`, threshold selection, and metric choice (AUC over accuracy).

---

## Modeling Approach

### Gradient Boosting — From First Principles

Before any code, the notebook derives what the model is actually doing:

1. **Base prediction** — log-odds of the mean target probability
2. **Pseudo-residuals** — per-sample error `rᵢ = yᵢ − pᵢ`
3. **Split selection** — Similarity Score and Gain evaluated across all candidate splits
4. **Leaf weight computation** — `wⱼ = Σrᵢ / Σ[pᵢ(1−pᵢ)] + λ`
5. **Model update** — `F₁(x) = F₀(x) + η × wⱼ`

This grounding makes hyperparameter choices (learning rate, max depth, lambda) interpretable rather than arbitrary.

### XGBoost

- Regularized objective combining loss and penalty terms (L1/L2)
- Second-order Taylor expansion for precise gradient optimization
- Post-pruning via `gamma`; stochasticity via `subsample` and `colsample_bytree`
- `scale_pos_weight` tuned to address class imbalance

### LightGBM

- Histogram-based splitting — reduces complexity from `O(data × features)` to `O(bins × features)`
- Leaf-wise tree growth — higher accuracy per tree but requires careful regularization (`num_leaves`, `min_data_in_leaf`)
- GOSS (Gradient-based One-Side Sampling) — focuses computation on under-trained samples
- EFB (Exclusive Feature Bundling) — reduces dimensionality on sparse features
- Slightly more balanced confusion matrix out of the box vs. XGBoost on this dataset

---

## Results

### XGBoost

| | Training | Test |
|---|---|---|
| Accuracy | 80.38% | 77.36% |
| ROC AUC | 0.8877 | 0.8514 |
| F1 Score | 0.7991 | 0.7695 |

**Tuned** (`GridSearchCV`, 5-fold CV, `scoring='roc_auc'`):

| ROC AUC | F1 Score |
|---|---|
| **0.8555** | **0.7788** |

Best params: `gamma=1.0, learning_rate=0.1, max_depth=5, reg_lambda=10, scale_pos_weight=1`

### LightGBM

| | Training | Test |
|---|---|---|
| Accuracy | 80.47% | 77.86% |
| ROC AUC | 0.8846 | 0.8544 |
| F1 Score | 0.8009 | 0.7769 |

**Tuned:**

| ROC AUC | F1 Score |
|---|---|
| 0.8537 | 0.7712 |

### Analysis

The minimal gap between training and test metrics across both models confirms generalization stability — neither model is overfitting despite the class imbalance. LightGBM identifies more true defaulters out of the box (higher recall), while XGBoost's tuned version achieves a better precision-recall balance. In a financial risk context, the cost asymmetry between false negatives (missed defaulters) and false positives (denied creditworthy borrowers) makes this tradeoff a deliberate business decision, not just a model metric.

---

## Setup

```bash
git clone https://github.com/<your-username>/credit-risk-prediction.git
cd credit-risk-prediction

pip install xgboost lightgbm scikit-learn pandas numpy matplotlib seaborn quietml

# Download dataset via Kaggle API
kaggle datasets download adilshamim8/credit-risk-benchmark-dataset
```

Run `notebook.ipynb` top to bottom. Theory cells precede each implementation block.

---

## Project Structure

```
credit-risk-prediction/
│
├── notebook.ipynb       # Theory walkthrough + full implementation
├── README.md            # This file
└── assets/              # Confusion matrices, correlation heatmap (optional)
```

---

## Key Concepts

- Binary classification under class imbalance
- Gradient boosting internals: pseudo-residuals, Similarity Score, Gain
- Probability calibration and ROC AUC as the primary evaluation metric
- Precision-recall tradeoff in financial risk decision-making
- Hyperparameter tuning with `GridSearchCV` (5-fold CV)
- Confusion matrix analysis: false-positive vs. false-negative cost asymmetry
- Algorithmic comparison: level-wise (XGBoost) vs. leaf-wise (LightGBM) tree growth

---

## References
- [Dataset on Kaggle](https://www.kaggle.com/datasets/adilshamim8/credit-risk-benchmark-dataset)
