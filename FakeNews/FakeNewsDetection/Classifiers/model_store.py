"""Shared TF-IDF vectorizer and classifier cache/training manager for the Flask app."""

import argparse
import inspect
import json
import os
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

PACKAGE_DIR = Path(__file__).resolve().parent.parent
APP_ROOT = PACKAGE_DIR.parent
REPO_ROOT = APP_ROOT.parent
SAVED_MODELS_DIR = PACKAGE_DIR / "saved_models"

VECTORIZER_FILE = SAVED_MODELS_DIR / "tfidf_vectorizer.joblib"
METRICS_FILE = SAVED_MODELS_DIR / "metrics.json"
MODEL_FILES = {
    "logistic_regression": SAVED_MODELS_DIR / "logistic_regression.joblib",
    "random_forest": SAVED_MODELS_DIR / "random_forest.joblib",
    "xgboost": SAVED_MODELS_DIR / "xgboost.joblib",
}

_CACHE = {"vectorizer": None, "models": {}, "metrics": None}


def models_exist():
    """Return True if the vectorizer and all three trained models exist on disk."""
    return VECTORIZER_FILE.exists() and all(path.exists() for path in MODEL_FILES.values())


def _create_tfidf_vectorizer():
    return TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_df=0.85,
        min_df=0.01,
    )


def _create_logistic_regression():
    init_params = inspect.signature(LogisticRegression.__init__).parameters
    default_solver = init_params["solver"].default
    if "l1_ratio" in init_params and init_params["l1_ratio"].default == 0.0:
        solver = "auto" if default_solver == "auto" else "liblinear"
        return LogisticRegression(l1_ratio=1.0, solver=solver, max_iter=1000)
    return LogisticRegression(penalty="l1", solver="liblinear", max_iter=1000)


def find_dataset_csv():
    """Locate Complete_DataSet_Clean.csv in standard locations."""
    env_path = os.environ.get("FAKE_NEWS_DATASET_CSV")
    candidates = []
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(
        [
            APP_ROOT / "Complete_DataSet_Clean.csv",
            REPO_ROOT / "GradProjectFakeNewsDetection" / "data" / "Complete_DataSet_Clean.csv",
            REPO_ROOT / "Complete_DataSet_Clean.csv",
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Complete_DataSet_Clean.csv not found and no pre-trained models exist in "
        f"{SAVED_MODELS_DIR}. Place Complete_DataSet_Clean.csv in {APP_ROOT} or set "
        "the FAKE_NEWS_DATASET_CSV environment variable."
    )


def train_and_save_all(dataset_csv=None, verbose=True):
    """Train TF-IDF + Logistic Regression, Random Forest, and XGBoost and save to disk."""
    csv_path = Path(dataset_csv) if dataset_csv else find_dataset_csv()
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if verbose:
        print(f"Loading dataset from {csv_path} ...", flush=True)

    header_cols = list(pd.read_csv(csv_path, nrows=0).columns)
    text_col = next(
        (c for c in ("body", "text", "bodyText", "content") if c in header_cols),
        None,
    )
    label_col = next(
        (c for c in ("fakeness", "label") if c in header_cols),
        None,
    )
    if text_col is None or label_col is None:
        raise ValueError(
            f"Expected text column ('body'/'text') and label column ('fakeness'/'label') "
            f"in {csv_path}, but found columns: {header_cols}"
        )

    df_all = pd.read_csv(csv_path, usecols=[text_col, label_col]).dropna()
    X_body_text = df_all[text_col].astype(str).values
    y = df_all[label_col].astype(int).values
    unique_classes = sorted(set(y.tolist()))
    if len(unique_classes) < 2:
        raise ValueError(
            f"Training requires both real (0) and fake (1) articles, but {csv_path} "
            f"only contains class {unique_classes}. Use the combined Complete_DataSet_Clean.csv "
            "(containing NYT/Guardian real news + Kaggle fake news), not FakeNews_Clean_All.csv."
        )
    if verbose:
        print(
            f"Loaded {len(df_all):,} articles (columns: '{text_col}', '{label_col}', "
            f"classes: {unique_classes}) in {time.time() - t0:.1f}s.",
            flush=True,
        )

    t1 = time.time()
    if verbose:
        print("Fitting TF-IDF vectorizer ...", flush=True)
    tfidf = _create_tfidf_vectorizer()
    X_body_tfidf = tfidf.fit_transform(X_body_text)
    if verbose:
        print(
            f"TF-IDF matrix shape: {X_body_tfidf.shape} ({time.time() - t1:.1f}s).",
            flush=True,
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X_body_tfidf, y, test_size=0.2, random_state=1234
    )

    classifiers = {
        "logistic_regression": _create_logistic_regression(),
        "random_forest": RandomForestClassifier(
            n_estimators=100, n_jobs=-1, random_state=1234
        ),
        "xgboost": XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=1234),
    }

    metrics = {
        "dataset_rows": int(len(df_all)),
        "features": int(X_body_tfidf.shape[1]),
        "models": {},
    }

    joblib.dump(tfidf, VECTORIZER_FILE, compress=3)
    _CACHE["vectorizer"] = tfidf

    for name, clf in classifiers.items():
        ts = time.time()
        if verbose:
            print(f"Training {name} ...", flush=True)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        f1 = round(float(f1_score(y_test, preds, average="macro") * 100), 2)
        acc = round(float(accuracy_score(y_test, preds) * 100), 2)
        metrics["models"][name] = {"f1_macro": f1, "accuracy": acc}
        joblib.dump(clf, MODEL_FILES[name], compress=3)
        _CACHE["models"][name] = clf
        if verbose:
            print(
                f"  -> {name}: F1={f1:.2f}%, Accuracy={acc:.2f}% ({time.time() - ts:.1f}s)",
                flush=True,
            )

    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _CACHE["metrics"] = metrics
    if verbose:
        print(f"Saved all models and metrics to {SAVED_MODELS_DIR}", flush=True)
    return metrics


def _ensure_loaded(model_name):
    if _CACHE["vectorizer"] is not None and model_name in _CACHE["models"]:
        return _CACHE["vectorizer"], _CACHE["models"][model_name]

    if not VECTORIZER_FILE.exists() or not MODEL_FILES[model_name].exists():
        train_and_save_all()
        return _CACHE["vectorizer"], _CACHE["models"][model_name]

    if _CACHE["vectorizer"] is None:
        _CACHE["vectorizer"] = joblib.load(VECTORIZER_FILE)
    if model_name not in _CACHE["models"]:
        _CACHE["models"][model_name] = joblib.load(MODEL_FILES[model_name])

    return _CACHE["vectorizer"], _CACHE["models"][model_name]


def predict_news(model_name, texts):
    """Predict whether news text(s) are real (0) or fake (1)."""
    tfidf, model = _ensure_loaded(model_name)
    X_data = tfidf.transform(texts)
    pred = model.predict(X_data)
    return 0 if int(pred[0]) == 0 else 1


def get_model_metrics():
    """Return cached test-set metrics if available."""
    if _CACHE["metrics"] is not None:
        return _CACHE["metrics"]
    if METRICS_FILE.exists():
        _CACHE["metrics"] = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        return _CACHE["metrics"]
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Train and save TF-IDF, Logistic Regression, Random Forest, and XGBoost models."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to Complete_DataSet_Clean.csv (auto-detected if omitted).",
    )
    args = parser.parse_args()
    train_and_save_all(dataset_csv=args.dataset, verbose=True)


if __name__ == "__main__":
    main()
