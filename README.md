# Model Evaluation Toolkit (CV, Confusion Matrix, ROC-AUC, PR)

## Run
```
pip install -r requirements.txt
python evaluate.py
```
Outputs: `cv_results.csv`, `test_results.csv`, `confusion_matrices.png`, `roc_pr_curves.png`.

## Setup
- Dataset: sklearn Breast Cancer, malignant downsampled → **375 samples, 18 positives (4.8%)**
- Models: Majority-class baseline, Logistic Regression (scaled, balanced weights), Random Forest (balanced weights)
- Validation: 5-fold `StratifiedKFold` (shuffled, seed 42) + 70/30 stratified hold-out

## Results (5-fold CV, mean ± std)
| Model | Accuracy | F1 | Recall | ROC-AUC | Avg Precision |
|---|---|---|---|---|---|
| Baseline | 0.952 ± 0.007 | 0.000 | 0.000 | 0.500 | 0.048 |
| Logistic Reg. | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 | 1.000 |
| Random Forest | 0.987 ± 0.015 | 0.818 ± 0.222 | 0.783 ± 0.296 | 0.999 ± 0.003 | 0.983 ± 0.033 |

## Accuracy is misleading here
- Baseline predicts "benign" always → **95.2% accuracy**, but **0 recall**, F1 = 0, ROC-AUC = 0.5
- Its confusion matrix shows every malignant case missed
- Accuracy gap between baseline and RF is only ~3.5 points; the F1/recall gap is huge

## ROC vs Precision-Recall
- ROC uses FPR = FP / (FP + TN); with a huge negative class, TN dominates, so FPR stays tiny even with many false positives → ROC-AUC looks flattering
- PR uses precision = TP / (TP + FP); no TN term, so it reacts directly to false positives among the rare class
- Prefer PR / Average Precision when positives are rare and the positive class is what you care about
- Here: RF ROC-AUC 0.999 vs AP 0.983 — PR exposes the gap ROC hides

## Model comparison and decision
- **Ship: Logistic Regression**
- Reasons:
  - Best on every CV metric, with zero variance across folds (RF recall std ≈ 0.30 means it missed positives in some folds)
  - Recall matters most for a screening task (a missed malignancy is costlier than a false alarm)
  - Simpler, faster, interpretable, calibrated probabilities
- Caveats (be honest):
  - Only 18 positives → ~3–4 per fold; a single case swings recall by 25–33%
  - Hold-out has ~6 positives, so its perfect scores for both models are **not** evidence of equality; trust CV
  - Perfect scores suggest this dataset is nearly linearly separable; on harder data expect RF to compete
  - Next steps: repeated stratified CV, threshold tuning on the PR curve, confidence intervals via bootstrap
