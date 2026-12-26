"""Shared TF-IDF vectorizer and classifier cache/training manager for the Flask app."""

import argparse
import inspect
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

PACKAGE_DIR = Path(__file__).resolve().parent.parent
APP_ROOT = PACKAGE_DIR.parent
REPO_ROOT = APP_ROOT.parent
SAVED_MODELS_DIR = PACKAGE_DIR / "saved_models"
STATIC_DIR = PACKAGE_DIR / "static"

VECTORIZER_FILE = SAVED_MODELS_DIR / "tfidf_vectorizer.joblib"
METRICS_FILE = SAVED_MODELS_DIR / "metrics.json"
MODEL_FILES = {
    "logistic_regression": SAVED_MODELS_DIR / "logistic_regression.joblib",
    "random_forest": SAVED_MODELS_DIR / "random_forest.joblib",
    "xgboost": SAVED_MODELS_DIR / "xgboost.joblib",
}
CHART_FILES = {
    "logistic_regression": STATIC_DIR / "logisticRegression_learningCurve.png",
    "random_forest": STATIC_DIR / "randomForest_learning_Curve.png",
    "xgboost": STATIC_DIR / "xgboost_learning_curve.png",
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
        max_features=10000,
        dtype=np.float32,
    )


def _create_logistic_regression():
    init_params = inspect.signature(LogisticRegression.__init__).parameters
    default_solver = init_params["solver"].default
    if "l1_ratio" in init_params and init_params["l1_ratio"].default == 0.0:
        solver = "auto" if default_solver == "auto" else "liblinear"
        return LogisticRegression(l1_ratio=1.0, solver=solver, max_iter=1000)
    return LogisticRegression(penalty="l1", solver="liblinear", max_iter=1000)


def _create_classifier(name):
    if name == "logistic_regression":
        return _create_logistic_regression()
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=60,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=1234,
        )
    if name == "xgboost":
        return XGBClassifier(
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=1234,
        )
    raise ValueError(f"Unknown model name: {name}")


def _save_learning_curve(name, X_train, y_train, X_test, y_test, out_path, verbose=True):
    """Generate a 4-panel learning curve (F1, Accuracy, Precision, Recall) PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_total = X_train.shape[0]
    fractions = [0.1, 0.25, 0.5, 0.75, 1.0]
    sizes = sorted({max(20, int(n_total * frac)) for frac in fractions})

    f1_tr, f1_te = [], []
    acc_tr, acc_te = [], []
    pre_tr, pre_te = [], []
    rec_tr, rec_te = [], []

    for n in sizes:
        clf = _create_classifier(name)
        clf.fit(X_train[:n], y_train[:n])
        y_pred_tr = clf.predict(X_train[:n])
        y_pred_te = clf.predict(X_test)

        f1_tr.append(f1_score(y_train[:n], y_pred_tr, zero_division=0))
        f1_te.append(f1_score(y_test, y_pred_te, zero_division=0))
        acc_tr.append(accuracy_score(y_train[:n], y_pred_tr))
        acc_te.append(accuracy_score(y_test, y_pred_te))
        pre_tr.append(precision_score(y_train[:n], y_pred_tr, zero_division=0))
        pre_te.append(precision_score(y_test, y_pred_te, zero_division=0))
        rec_tr.append(recall_score(y_train[:n], y_pred_tr, zero_division=0))
        rec_te.append(recall_score(y_test, y_pred_te, zero_division=0))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    panels = [
        (axes[0, 0], "F1-Score vs. Number of Training Samples", "F1-Score", f1_tr, f1_te),
        (axes[0, 1], "Accuracy vs. Number of Training Samples", "Accuracy", acc_tr, acc_te),
        (axes[1, 0], "Precision vs. Number of Training Samples", "Precision", pre_tr, pre_te),
        (axes[1, 1], "Recall vs. Number of Training Samples", "Recall", rec_tr, rec_te),
    ]
    for ax, title, ylabel, tr, te in panels:
        ax.set_title(title)
        ax.plot(sizes, tr, marker="o", label="Train")
        ax.plot(sizes, te, marker="o", label="Test")
        ax.set_xlabel("Number of Training Samples")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")

    fig.suptitle(f"Learning Curve — {name.replace('_', ' ').title()}", fontsize=15)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    if verbose:
        print(f"  -> Saved learning curve chart to {out_path}", flush=True)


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


def train_and_save_all(dataset_csv=None, verbose=True, update_charts=False):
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
            "(containing real + fake news), not FakeNews_Clean_All.csv."
        )
    if verbose:
        print(
            f"Loaded {len(df_all):,} articles (columns: '{text_col}', '{label_col}', "
            f"classes: {unique_classes}) in {time.time() - t0:.1f}s.",
            flush=True,
        )

    t1 = time.time()
    if verbose:
        print("Fitting TF-IDF vectorizer (float32, up to 10,000 n-gram features) ...", flush=True)
    tfidf = _create_tfidf_vectorizer()
    X_body_tfidf = tfidf.fit_transform(X_body_text)
    if verbose:
        print(
            f"TF-IDF matrix shape: {X_body_tfidf.shape} ({time.time() - t1:.1f}s).",
            flush=True,
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X_body_tfidf, y, test_size=0.2, random_state=1234, stratify=y
    )

    metrics = {
        "dataset_rows": int(len(df_all)),
        "features": int(X_body_tfidf.shape[1]),
        "models": {},
    }

    joblib.dump(tfidf, VECTORIZER_FILE, compress=3)
    _CACHE["vectorizer"] = tfidf

    for name in ("logistic_regression", "random_forest", "xgboost"):
        ts = time.time()
        if verbose:
            print(f"Training {name} ...", flush=True)
        clf = _create_classifier(name)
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
        if update_charts:
            _save_learning_curve(
                name, X_train, y_train, X_test, y_test, CHART_FILES[name], verbose=verbose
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
    parser.add_argument(
        "--update-charts",
        action="store_true",
        help="Also regenerate the 3 learning curve PNGs in FakeNewsDetection/static/.",
    )
    args = parser.parse_args()
    train_and_save_all(
        dataset_csv=args.dataset, verbose=True, update_charts=args.update_charts
    )


if __name__ == "__main__":
    main()
