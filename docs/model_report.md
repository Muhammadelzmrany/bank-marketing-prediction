# Model Report

## Objective

Predict whether a bank client subscribes to a term deposit (`yes` or `no`) using the Bank Marketing dataset.

## Data Snapshot

- Rows: `41,188`
- Columns: `21`
- Target distribution:
  - `no`: `36,548`
  - `yes`: `4,640`

## Training Setup

- Train/test split: `80/20`
- Split strategy: stratified by target
- Preprocessing:
  - numeric features scaled with `StandardScaler`
  - categorical features encoded with `OneHotEncoder(handle_unknown="ignore")`
- Imbalance handling: `RandomOverSampler(random_state=42)`
- Dimensionality reduction: `PCA(n_components=0.95)`
- Classifier: `SVC`
- Hyperparameter search: `GridSearchCV(cv=3, scoring="f1_macro")`

## Best Parameters

```text
classifier__C: 10
classifier__gamma: scale
classifier__kernel: rbf
```

## Final Test Metrics

```text
Accuracy: 0.8689002184996358

Confusion Matrix:
[[6393  917]
 [ 163  765]]

Classification Report:
              precision    recall  f1-score   support

          no       0.98      0.87      0.92      7310
         yes       0.45      0.82      0.59       928

    accuracy                           0.87      8238
   macro avg       0.71      0.85      0.75      8238
weighted avg       0.92      0.87      0.88      8238
```

![Final confusion matrix](assets/final-confusion-matrix.png)

## Notes

The model prioritizes recovering likely subscribers, which is reflected in the stronger recall for the `yes` class after oversampling and hyperparameter tuning.
