# Agricultural Distress Early Warning

Predicts which Indian districts are at risk of **rice-yield distress** (current yield below 80% of the prior three-year mean), using last year's crop, fertiliser, irrigation and weather data. Built with scikit-learn, tracked and registered with MLflow, explored in Power BI, and served as a Dockerised Streamlit app.

## Results (test period, 2010 onward)

| Metric | Value |
|---|---|
| Model | Random Forest, KNN imputation, 198 features |
| Stage | Pre-harvest (+Jan-Sep weather) |
| PR-AUC | 0.265 |
| ROC-AUC | 0.716 |
| Recall / Precision | 0.37 / 0.27 |
| Lift at 20% alert budget | 1.86x |

Distress is rare, so the model is a **prioritisation tool**: it ranks districts so that a limited number of alerts catch more distress than random selection (1.86x). Most alerts are still false alarms. Treat scores as a screen, not a verdict.

Split: train to 2006, validation 2007-2009, test 2010+. The alert threshold (0.274) was chosen on validation data to give a 20% alert budget.

## Project layout

| Path | Purpose |
|---|---|
| `agri_distress_pipeline.py` | Full pipeline: cleaning, features, imputation comparison, training, MLflow logging, CSV outputs |
| `model/` | Exported registered model (`model.skops`) and its input example |
| `app_data/` | Small CSVs and metadata the app reads |
| `app.py`, `model_loader.py`, `imputers.py`, `risk_utils.py` | Streamlit app and model-loading code |
| `tests/` | Unit tests (risk categories, model loading and scoring) |
| `Dockerfile`, `requirements-app.txt` | Container for the app |
| `requirements.txt` | Full pipeline environment |

## Run the pipeline

Place `crop_data.xls` in the project root, then:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
python agri_distress_pipeline.py
mlflow ui                     # optional: view runs
```

Outputs are written to `outputs/` and used by the Power BI report.

## Run the app

Locally:

```bash
pip install -r requirements-app.txt
streamlit run app.py
```

With Docker:

```bash
docker build -t agri-distress-app .
docker run -p 8501:8501 agri-distress-app
```

Open http://localhost:8501.

The **Score new data** tab accepts a CSV containing the 198 model feature columns (download the sample file in the app for the exact names). Extra columns such as district name or year are kept in the output. Missing feature columns are filled by the imputer, and the app warns when that happens.

## Notes

- The model was saved while `ScaledKNNImputer` lived in the training script, so `model_loader.py` registers the class under `__main__` before loading. Keep `imputers.py` and `model_loader.py` together.
- Load only models you trust: `.skops` files are loaded with an explicit allow-list of types.
- Source data (`crop_data.xls`), `mlruns/` and `outputs/` are not committed.
