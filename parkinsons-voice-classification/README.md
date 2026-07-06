# Parkinson's Disease Classification from Voice Measurements

Machine learning analysis of biomedical voice recordings to classify Parkinson's disease status, covering regression, classification, and clustering approaches — with an explicit audit of data leakage issues found (and fixed) during review.

## Goal

Explore whether vocal acoustic features (jitter, shimmer, noise-to-harmonic ratio, nonlinear dynamical measures) can distinguish Parkinson's patients from healthy individuals, and evaluate multiple modeling approaches (regression, classification, clustering) on the same dataset.

## Dataset

- **Source:** Oxford Parkinson's Disease Detection Dataset, created by Max Little (University of Oxford) in collaboration with the National Centre for Voice and Speech, Denver, CO.
- **Original citation:** Little, M. (2007). *Parkinsons* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C59C74
- **Related paper:** Little MA, McSharry PE, Hunter EJ, Ramig LO (2008), "Suitability of dysphonia measurements for telemonitoring of Parkinson's disease," IEEE Transactions on Biomedical Engineering.
- **License:** CC BY 4.0 — reused here with attribution.
- **File used in this repo:** `data/dataset.csv` — a 1195-row derivative distributed via Kaggle (see "Known limitations" below for an important caveat about this specific file).

## ⚠️ Known limitations (found during review)

This dataset and the original analysis had real methodological issues, documented here rather than hidden, because they materially affect how the results should be interpreted:

1. **Likely synthetic augmentation in the data file.** The original UCI dataset has 195 recordings from 31 subjects (147 Parkinson's, 48 healthy). This CSV has 1195 rows, but the `status` column shows exactly 147 rows at `1.0`, exactly 48 rows at `0.0`, and ~1000 rows as continuous values tightly clustered around 0.75. This is consistent with noise-perturbed synthetic duplicates layered on top of the original 195 recordings rather than genuinely independent patients. **Consequence:** a random train/test split can place a near-duplicate of a training row in the test set, inflating reported accuracy/F1 beyond what true generalization performance would be. Every metric in this repo should be read with that caveat in mind — a caveat noted directly in the notebook (see the markdown note after class binarization).

2. **Severe class imbalance:** ~96% Parkinson's vs ~4% healthy after binarizing `status`. Naive accuracy is a misleading metric here — precision/recall/F1 on the minority (healthy) class are the numbers that matter.

3. **Two bugs found and fixed in the original analysis** (see commit history / notebook markdown notes for details):
   - A stale-variable bug where a `class_weight='balanced'` model's reported metrics were actually computed from a leftover prediction array from an earlier hyperparameter sweep, not from the balanced model itself.
   - An oversampling step that (a) had the majority/minority class labels reversed, and (b) was applied to the *entire* dataset before the train/test split, leaking duplicated rows into the test set. Both are corrected in the current notebook: oversampling is now applied to the training partition only, after a stratified split, with the correct minority class upsampled.

## Methods covered

- **Regression** (predicting `PPE` from other features): Linear, Ridge, Lasso, Polynomial
- **Classification** (predicting `status`): Logistic Regression (with/without class balancing, hyperparameter tuning via `C`), Decision Tree (with overfitting diagnostics), Naive Bayes, Polynomial Logistic Regression
- **Clustering** (unsupervised): K-Means (elbow method), PCA + K-Means, Agglomerative Hierarchical Clustering — evaluated against true labels for reference only (clustering is unsupervised and not expected to recover labels)

## Key results (post-fix, evaluated on a genuinely held-out test set)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (`class_weight='balanced'`) | 0.974 | — | — | 0.987 (weighted) |
| Logistic Regression + corrected oversampling | 0.951 | 0.997 | 0.952 | 0.974 |

Even after fixing the leakage, minority-class (healthy) precision/recall remain the weak point — consistent with the small number of genuinely independent healthy examples in the source data (48 recordings from a handful of subjects).

## Conclusion

Vocal acoustic features (particularly PPE, spread1, HNR) show real association with Parkinson's status, and several models achieve strong aggregate metrics. However, given the likely data augmentation in this specific file and the small true sample size behind the minority class, these results should be treated as a methodology demonstration rather than a clinically validated diagnostic result. Unsupervised clustering was not effective at recovering the true labels, which is expected given it uses no label information.

## Repo structure

```
.
├── parkinsons_classification.ipynb   # Full analysis notebook (fixed & re-executed)
├── data/
│   └── dataset.csv                   # Voice measurement dataset (CC BY 4.0, see citation above)
├── requirements.txt
└── README.md
```

## Running it

```bash
pip install -r requirements.txt
jupyter notebook parkinsons_classification.ipynb
```
