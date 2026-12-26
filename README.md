# Graduation Project 2018 — Fake News Detection

Detecting fake news by collecting articles from **The New York Times** and **The Guardian** APIs, combining them with the Kaggle fake news dataset (`fake.csv`), cleaning the text corpus, and training Logistic Regression, Random Forest, and XGBoost classifiers using TF-IDF features.

Updated from Python 2.7 (2018) to **Python 3.12+** and modern data-science libraries (`pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `pymongo`, `beautifulsoup4`, `requests`).

## Setup (Python 3.12+)

```bash
python3 -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Project Structure

- `GradProjectFakeNewsDetection/utils.py` — Shared project paths, vectorized text cleaning, scikit-learn compatibility helpers, TF-IDF plotting, and `CrossValidation` learning-curve evaluation.
- `GradProjectFakeNewsDetection/Scraping_Data/`
  - `Scraping_NYT_Data.py` — Collects NYT articles via the Article Search API into MongoDB (`NYT_API_KEY` env var or `NYT_API_KEY.txt`, `MONGODB_URI` env var).
  - `TheGuardian_Scraping_Data.py` — Downloads daily Guardian JSON dumps (`GUARDIAN_API_KEY` env var or `Guardian_API_KEY.txt`).
- `GradProjectFakeNewsDetection/Cleaning_The_Data/`
  - `FakeNews_Notebook.py` — Cleans `fake.csv` and outputs `FakeNews_Clean_All.csv`.
  - `The_Guardian_Data_Preperation.py` — Combines and cleans Guardian JSON dumps into `Clean_TheGuardian_Combined_No_Slash.csv`.
  - `NYT_Cleaning.py` — Cleans and combines NYT CSV exports into `NYT_Combined_Clean_APR_4_No_Slash.csv`.
- `GradProjectFakeNewsDetection/Training/`
  - `CombineAndCleanData.py` — Merges NYT, Guardian, and Kaggle cleaned CSVs into `Complete_DataSet_Clean.csv`.
  - `LogisticRegressionTraining.py` — Trains and evaluates Logistic Regression with learning curves.
  - `RandomForestTraining.py` — Trains and evaluates Random Forest with learning curves.
  - `XGBoostTraining.py` — Trains and evaluates XGBoost with learning curves.
- `GradProjectFakeNewsDetection/Modeling_and_Grid_Search/`
  - `Grid_Search.py` — Hyperparameter search over TF-IDF n-grams, `max_df`, `min_df`, and regularization.
  - `Combinig_The_Data_Set_and_Modeling.py` — Runs Logistic Regression, Random Forest, and XGBoost on the combined dataset.
  - `Combinig the dataset and Modeling.py` — End-to-end combine + grid search + headline/body model evaluation script.

## Usage Examples

By default, cleaned and combined CSVs are stored under `GradProjectFakeNewsDetection/data/` (override with `--output` / `--input` or the `FAKE_NEWS_DATA_DIR` environment variable).

```bash
# 1. Clean the included Kaggle fake news dataset
python GradProjectFakeNewsDetection/Cleaning_The_Data/FakeNews_Notebook.py

# 2. (Optional) Scrape and clean Guardian & NYT data
python GradProjectFakeNewsDetection/Scraping_Data/TheGuardian_Scraping_Data.py
python GradProjectFakeNewsDetection/Cleaning_The_Data/The_Guardian_Data_Preperation.py
python GradProjectFakeNewsDetection/Cleaning_The_Data/NYT_Cleaning.py --inputs path/to/nyt1.csv path/to/nyt2.csv

# 3. Combine cleaned datasets
python GradProjectFakeNewsDetection/Training/CombineAndCleanData.py

# 4. Run grid search or train individual models
python GradProjectFakeNewsDetection/Modeling_and_Grid_Search/Grid_Search.py
python GradProjectFakeNewsDetection/Training/LogisticRegressionTraining.py
python GradProjectFakeNewsDetection/Training/RandomForestTraining.py
python GradProjectFakeNewsDetection/Training/XGBoostTraining.py
```

Pass `--no-plot` (or `--save-plot path/to/chart.png`) when running in headless environments.
