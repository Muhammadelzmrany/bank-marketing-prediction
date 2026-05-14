# Bank Marketing Term Deposit Prediction

Streamlit application and training notebook for predicting whether a bank client is likely to subscribe to a term deposit after a marketing campaign.

The project uses the UCI Bank Marketing dataset, builds a preprocessing and SVM classification pipeline, handles class imbalance with random oversampling, and ships a trained model artifact for immediate inference in the Streamlit app.

## Highlights

- Dataset: Bank Marketing `bank-additional-full.csv` with 41,188 rows and 20 input features.
- Task: binary classification for the target variable `y` (`yes` or `no`).
- Pipeline: `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `RandomOverSampler`, `PCA`, and tuned `SVC`.
- Best model: `C=10`, `gamma=scale`, `kernel=rbf`.
- Final test accuracy: `86.89%`.
- Final recall for subscribers (`yes`): `82%`.

## App Preview

![Streamlit app preview](docs/assets/streamlit-app-preview.png)

Run the app locally and score a client profile from the sidebar:

```powershell
streamlit run app.py
```

## Results

### Class Balance Before and After Oversampling

![Target distribution before oversampling](docs/assets/target-before-oversampling.png)

![Target distribution after oversampling](docs/assets/target-after-oversampling.png)

![Oversampling comparison](docs/assets/oversampling-comparison.png)

### Exploratory Analysis

![Age distribution by target](docs/assets/age-distribution-by-target.png)

![Job vs target](docs/assets/job-vs-target.png)

![Education vs target](docs/assets/education-vs-target.png)

![Numeric correlation heatmap](docs/assets/numeric-correlation-heatmap.png)

### Final Confusion Matrix

![Final confusion matrix](docs/assets/final-confusion-matrix.png)

## Project Structure

```text
.
|-- app.py
|-- computation_project.ipynb
|-- svm_bank_model.pkl
|-- requirements.txt
|-- runtime.txt
|-- data/
|   `-- README.md
`-- docs/
    |-- model_report.md
    `-- assets/
```

## Quickstart

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3. Start the Streamlit app:

```powershell
streamlit run app.py
```

The app uses the included `svm_bank_model.pkl`, so the CSV dataset is not required for inference.

## Training Notebook

Open `computation_project.ipynb` to review the full workflow:

- load the Bank Marketing dataset
- inspect missing values and duplicates
- visualize target imbalance and key relationships
- build a preprocessing pipeline
- oversample the minority class
- apply PCA
- train and tune an SVM classifier
- export the best model to `svm_bank_model.pkl`

To rerun the notebook, place the CSV at:

```text
data/bank-additional-full.csv
```

The notebook also keeps a fallback to the original local dataset path used during development.

## Dataset

Dataset source: [UCI Machine Learning Repository - Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank%2B).

Citation from UCI:

```text
Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
```

The dataset is licensed by UCI under CC BY 4.0. The raw CSV is intentionally not committed; see `data/README.md`.
