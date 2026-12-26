# Graduation Project 2018 — Fake News Detection

Detecting fake news by collecting articles from **The New York Times** and **The Guardian** APIs, combining them with the Kaggle fake news dataset (`fake.csv`), cleaning the text corpus, training **Logistic Regression**, **Random Forest**, and **XGBoost** classifiers using TF-IDF features, and serving predictions through a **Flask web application** (`FakeNews/`).

Updated from Python 2.7 / 3.6 (2018) to **Python 3.12+** and modern libraries (`flask 3`, `flask-sqlalchemy 3`, `pandas 3`, `numpy 2`, `scikit-learn 1.10`, `xgboost 3.5`, `matplotlib`, `seaborn`, `pymongo 4`, `beautifulsoup4`, `requests`).

## Quick Start (Python 3.12+)

```bash
python3 -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Run the Fake News Detection Web App (UI + Classifiers + Visualizations)

```bash
python FakeNews/run.py
```

Or open `GradProjectFakeNewsDetection.sln` (or `FakeNews/FakeNews.sln`) in Visual Studio, make sure `FakeNews` is set as the Startup Project with your `.venv` / Python 3.12 environment active, and press **F5**.

The web app opens at `http://127.0.0.1:5000` with:
- **Home** — Learning curve carousel (Logistic Regression, Random Forest, XGBoost) and model metrics.
- **Register / Login / Account** — SQLite user authentication (`FakeNews/FakeNewsDetection/site.db`, auto-created on first run).
- **To Test News** — Live fake-vs-real news classification using **Logistic Regression**, **Random Forest**, or **XGBoost** (loaded instantly from pre-trained models in `FakeNews/FakeNewsDetection/saved_models/`).
- **Results** — History of all checked articles and classifier verdicts.

*(To retrain the web app's models from scratch, run `python FakeNews/run.py --retrain --update-charts`.)*

### Build a Fresh Modern Dataset (250,000 Balanced Articles)

To replace the 2016–2018 corpus with a fresh, deduplicated 50/50 balanced dataset (live 2026 Guardian/BBC RSS + optional 2024–2026 Guardian API + 2020–2025 BBC News + verified Hugging Face corpora: WELFake, fake-news-80k, GonzaloA, OpenSources) and retrain all 3 models:

```bash
python GradProjectFakeNewsDetection/Scraping_Data/Build_Modern_Dataset.py --total 250000 --retrain --update-charts
```

*(Optional: pass `--guardian-api-key YOUR_KEY` or set `GUARDIAN_API_KEY` from [The Guardian Open Platform](https://open-platform.theguardian.com/access/) to also include up to 20,000 full 2024–2026 Guardian articles.)*

## Project Structure

- `FakeNews/` — Flask web application UI (`run.py`, `FakeNewsDetection/`, `FakeNews.pyproj`, `FakeNews.sln`) with pre-trained TF-IDF + Logistic Regression / Random Forest / XGBoost models and learning curve visualizations.
- `GradProjectFakeNewsDetection/` — Data collection, cleaning, grid search, and model training pipeline:
  - `utils.py` — Shared project paths, vectorized text cleaning, scikit-learn compatibility helpers, TF-IDF plotting, and `CrossValidation` learning-curve evaluation.
  - `Scraping_Data/` — `Scraping_NYT_Data.py`, `TheGuardian_Scraping_Data.py`.
  - `Cleaning_The_Data/` — `FakeNews_Notebook.py`, `The_Guardian_Data_Preperation.py`, `NYT_Cleaning.py`, `fake.csv`.
  - `Training/` — `CombineAndCleanData.py`, `LogisticRegressionTraining.py`, `RandomForestTraining.py`, `XGBoostTraining.py`.
  - `Modeling_and_Grid_Search/` — `Grid_Search.py`, `Combinig_The_Data_Set_and_Modeling.py`, `Combinig the dataset and Modeling.py`.

## Offline Training Pipeline Examples

By default, intermediate CSVs are stored under `GradProjectFakeNewsDetection/data/` (override with `--output` / `--input` or `FAKE_NEWS_DATA_DIR`).

```bash
# 1. Clean the included Kaggle fake news dataset
python GradProjectFakeNewsDetection/Cleaning_The_Data/FakeNews_Notebook.py --plot

# 2. (Optional) Scrape and clean Guardian & NYT data
python GradProjectFakeNewsDetection/Scraping_Data/TheGuardian_Scraping_Data.py
python GradProjectFakeNewsDetection/Cleaning_The_Data/The_Guardian_Data_Preperation.py
python GradProjectFakeNewsDetection/Cleaning_The_Data/NYT_Cleaning.py --inputs path/to/nyt1.csv

# 3. Combine cleaned datasets
python GradProjectFakeNewsDetection/Training/CombineAndCleanData.py

# 4. Run grid search or train individual models
python GradProjectFakeNewsDetection/Modeling_and_Grid_Search/Grid_Search.py
python GradProjectFakeNewsDetection/Training/LogisticRegressionTraining.py
python GradProjectFakeNewsDetection/Training/RandomForestTraining.py
python GradProjectFakeNewsDetection/Training/XGBoostTraining.py
```

Pass `--no-plot` (or `--save-plot path/to/chart.png`) when running training scripts in headless environments.
