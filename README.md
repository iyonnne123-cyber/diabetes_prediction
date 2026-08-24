# Assignment 01 — Diabetes Risk Prediction Intelligent System

Intelligent System Development, Assignment 01 (Instructor: Dinh Que Tran, Ph.D., Assoc. Prof.)

## What this is

A small intelligent system that predicts diabetes risk from patient clinical/demographic data, built
following the pipeline: **Raw Data → Feature Representation → Traditional ML → Prediction → Application**.

## Contents

| File | Purpose |
|---|---|
| `assignment01_diabetes.ipynb` | Full notebook: all 22 required sections, executed with outputs (EDA, models, experiments, evaluation, application, reflection). |
| `diabetes_prediction_dataset.csv` | Dataset (100,000 patient records, Kaggle "Diabetes Prediction Dataset"). |
| `app.py` | Standalone application script — loads the trained model and demonstrates the full input → prediction pipeline on 3 new patient cases. |
| `diabetes_model.joblib` | Trained final model (Random Forest) + feature schema, produced by the notebook and consumed by `app.py`. |
| `requirements.txt` | Python dependencies. |
| `*.png` | Figures exported from the notebook (distributions, correlation matrix, confusion matrices, experiment plots, feature importance). |

## How to run

### 1. Set up the environment

```bash
python3 -m pip install -r requirements.txt
```

### 2. Run the notebook (trains everything, regenerates `diabetes_model.joblib`)

```bash
jupyter notebook assignment01_diabetes.ipynb
```

Run all cells top to bottom (`Kernel → Restart & Run All`). This will:
- load and analyze the dataset,
- build the feature representation,
- split train/test,
- train a baseline + 4 traditional ML models,
- run 3 controlled experiments,
- train and save the final model to `diabetes_model.joblib`.

### 3. Run the standalone application

Once the notebook has been run at least once (so `diabetes_model.joblib` exists):

```bash
python3 app.py
```

This loads the saved model and prints predictions for 3 demonstration patient cases, showing the complete
`Input → Feature Representation → Model → Prediction` pipeline outside the notebook.

## Dataset source

Kaggle — "Diabetes Prediction Dataset"
(`https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset`)

## Reproducibility notes

- `random_state=42` is used throughout for reproducible splits and model training.
- The train/test split is stratified on the target to preserve class balance (diabetes prevalence ≈ 8.5%).
- The notebook is self-contained and runs top-to-bottom without manual intervention, given the CSV file
  in the same directory.
