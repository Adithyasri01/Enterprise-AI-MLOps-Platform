# Enterprise AI MLOps Platform

**Author:** Adithya Kumar Sridhar  
**Status:** Research engineering baseline; real-data evaluation pending.

## Overview
Five Python modules form a reproducible fraud modelling and monitoring workflow.

## Modules
- `01_fraud.py`
- `02_training.py`
- `03_serving.py`
- `04_monitoring.py`
- `05_governance.py`

## Architecture
```mermaid
flowchart TD
 A[Public data] --> B[Ingestion and validation]
 B --> C[Feature processing]
 C --> D[Evaluation]
 D --> E[Results and serving interface]
```

## Dataset provenance
[Official source](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Download creditcard.csv from the source (Kaggle login may be required), then run `python download_datasets.py /path/to/creditcard.csv`. Raw data is not bundled. Check source terms before redistribution. No other datasets are required for this implementation.

## Colab
Upload `Master_Colab.ipynb` and this repository ZIP when prompted. Run cells in order. For the fraud project, upload the original CSV when requested. The separate `Download_Dataset.ipynb` exports a private dataset archive. Do not publish it without checking rights.

## Local execution
```bash
python -m pip install -r requirements.txt
# Acquire data using instructions above
python run.py
python -m pytest -q
```

## Interface
Run `uvicorn app:app` after training; POST /predict accepts a features mapping. Only load trusted model artifacts. Dockerfile supplied; mount the generated results directory at /app/results. Docker and CI have not been executed here.

## Evaluation
`results/metrics.json` is generated only after execution. Chronological 60/20/20 split; select model and threshold on validation; report test PR-AUC (average precision), ROC-AUC, F1, precision, recall, local latency, KS drift and permutation importance. Baseline uses threshold 0.5 unless selected. No causal fairness or financial savings claims.

## Limitations and roadmap
Local feature processing and joblib persistence, not a real feature store or MLflow registry. Drift is descriptive, not automatic retraining. Permutation importance is not SHAP. No production load testing, authentication or governance certification. External downloads and full runs remain unverified. No accuracy targets are presented as results.

## Repository structure
`modules/`, `tests/`, `.github/workflows/`, `run.py`, `app.py`, `download_datasets.py`, `Master_Colab.ipynb`, `Download_Dataset.ipynb`, `requirements.txt`, `Dockerfile`.
