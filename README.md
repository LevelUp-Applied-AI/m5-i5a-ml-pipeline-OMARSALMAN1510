# Integration 5A — ML Evaluation Pipeline

Module 5 Week A integration task for AI.SPIRE Applied AI & ML Systems.

---

## Setup

```bash
pip install -r requirements.txt
python evaluation_pipeline.py
```

---

## Project Overview

This project builds a structured machine learning evaluation pipeline to compare **5 model configurations** on the Petra Telecom churn dataset using:

- ColumnTransformer
- Pipeline
- Stratified train/test split
- Stratified 5-fold cross-validation
- Final evaluation on a held-out test set

The goal is to identify the best-performing real model for churn prediction while comparing it against dummy baselines to show why accuracy alone is misleading.

---

## Models Compared

### Real Models
- Logistic Regression (default)
- Logistic Regression (L1, C=0.1)
- RidgeClassifier

### Dummy Baselines
- DummyClassifier (most_frequent)
- DummyClassifier (stratified)

---

## Pipeline Steps

1. Load dataset
2. Drop customer_id (if exists)
3. Separate X and y (churned)
4. Preprocess:
   - StandardScaler for numericِ
   - OneHotEncoder for categorical
5. Train/test split (80/20, stratified)
6. 5-fold cross-validation on training set
7. Evaluate using accuracy, precision, recall, F1
8. Select best model based on F1
9. Final evaluation on test set

---

## Cross-Validation Results

| Model                  | Mean Accuracy | Std Accuracy | Mean Precision | Mean Recall | Mean F1 |
|------------------------|---------------|--------------|----------------|-------------|---------|
| RidgeClassifier        | 0.611         | 0.033        | 0.236          | 0.621       | 0.341   |
| LogReg_L1              | 0.606         | 0.025        | 0.234          | 0.626       | 0.340   |
| LogReg_default         | 0.612         | 0.029        | 0.232          | 0.600       | 0.334   |
| Dummy_stratified       | 0.745         | 0.018        | 0.183          | 0.164       | 0.173   |
| Dummy_most_frequent    | 0.838         | 0.000        | 0.000          | 0.000       | 0.000   |

---

## Best Model

RidgeClassifier (based on highest F1)

---

## Final Test Results

- Accuracy: 0.653
- Precision: 0.269
- Recall: 0.653
- F1: 0.381

---

## Recommendation

RidgeClassifier is recommended because it achieved the highest F1 score among real models and performed well on unseen data. Accuracy alone is misleading because the most-frequent dummy achieved high accuracy while failing completely to detect churners. The selected model provides a better balance between precision and recall, which is important because missing churners is costly. Compared to the stratified dummy, the model clearly learns meaningful patterns. The test results align with cross-validation, showing good generalization.

---

## Submission

Include in PR:
- CV table
- Test metrics
- Recommendation
- PR link in TalentLMS

---

## License

Educational use only.
