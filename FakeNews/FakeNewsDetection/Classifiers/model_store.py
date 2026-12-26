"""Shared TF-IDF vectorizer and classifier cache/training manager for the Flask app."""

import argparse
import inspect
import json
import os
import re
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

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CACHE = {"vectorizer": None, "models": {}, "metrics": None}


def models_exist():
    """Return True if the vectorizer and all three trained models exist on disk."""
    return VECTORIZER_FILE.exists() and all(path.exists() for path in MODEL_FILES.values())


def _create_tfidf_vectorizer(n_docs=10000):
    """Create a rich sublinear TF-IDF vectorizer that works on both tweets and full articles."""
    min_df = 5 if n_docs >= 500 else 1
    return TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=0.90,
        max_features=50000,
        sublinear_tf=True,
        dtype=np.float32,
    )


def _create_logistic_regression():
    """Use L2-regularized balanced Logistic Regression (retains dense signals on short tweets)."""
    init_params = inspect.signature(LogisticRegression.__init__).parameters
    if "l1_ratio" in init_params and init_params["l1_ratio"].default == 0.0:
        return LogisticRegression(
            l1_ratio=0.0,
            class_weight="balanced",
            max_iter=1000,
            solver="auto",
        )
    return LogisticRegression(
        penalty="l2",
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
    )


def _create_classifier(name):
    if name == "logistic_regression":
        return _create_logistic_regression()
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=60,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=1234,
        )
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.15,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=1234,
        )
    raise ValueError(f"Unknown model name: {name}")


def _extract_tweet_lead(text, max_chars=240):
    """Extract a tweet-length 1-2 sentence opening lead from a full news article."""
    s = str(text).strip()
    parts = _SENTENCE_SPLIT_RE.split(s)
    lead = " ".join(parts[:2])[:max_chars].strip()
    return lead if len(lead) >= 30 else s[:max_chars].strip()


def _build_multilength_training_data(df_train, text_col, label_col, headline_col=None):
    """Augment training data with full articles + tweet-length headlines & opening leads.

    This removes the length mismatch where models trained only on 800-word articles
    mistakenly flag 15-30 word real news tweets as fake.
    """
    texts = []
    labels = []

    bodies = df_train[text_col].astype(str).values
    ys = df_train[label_col].astype(int).values
    headlines = (
        df_train[headline_col].fillna("").astype(str).values
        if headline_col and headline_col in df_train.columns
        else [""] * len(df_train)
    )

    for body_s, head_s, lbl in zip(bodies, headlines, ys):
        body_clean = body_s.strip()
        head_clean = head_s.strip()
        if len(body_clean) >= 30:
            texts.append(body_clean)
            labels.append(lbl)
        if len(head_clean) >= 20:
            texts.append(head_clean)
            labels.append(lbl)
        lead = _extract_tweet_lead(body_clean)
        if len(lead) >= 30 and lead != body_clean:
            snippet = f"{head_clean}. {lead}" if head_clean and head_clean not in lead else lead
            texts.append(snippet[:320])
            labels.append(lbl)

    return texts, np.array(labels, dtype=np.int32)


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
    headline_col = next(
        (c for c in ("headline", "title", "head_clean") if c in header_cols),
        None,
    )
    source_col = "source" if "source" in header_cols else None

    if text_col is None or label_col is None:
        raise ValueError(
            f"Expected text column ('body'/'text') and label column ('fakeness'/'label') "
            f"in {csv_path}, but found columns: {header_cols}"
        )

    usecols = [text_col, label_col]
    if headline_col:
        usecols.append(headline_col)
    if source_col:
        usecols.append(source_col)

    df_all = pd.read_csv(csv_path, usecols=usecols).dropna(subset=[text_col, label_col])

    # Drop noisy partisan 'opensources_bias' entries if present so normal political tweets
    # aren't misclassified as fake news
    if source_col:
        before = len(df_all)
        df_filtered = df_all[df_all[source_col] != "opensources_bias"]
        if df_filtered[label_col].nunique() >= 2 and len(df_filtered) > 0:
            dropped = before - len(df_filtered)
            if dropped > 0 and verbose:
                print(
                    f"Filtered out {dropped:,} noisy 'opensources_bias' partisan rows "
                    "to reduce false positives on real political news/tweets.",
                    flush=True,
                )
            df_all = df_filtered

    df_all = df_all.reset_index(drop=True)
    y_all = df_all[label_col].astype(int).values
    unique_classes = sorted(set(y_all.tolist()))
    if len(unique_classes) < 2:
        raise ValueError(
            f"Training requires both real (0) and fake (1) articles, but {csv_path} "
            f"only contains class {unique_classes}. Use the combined Complete_DataSet_Clean.csv "
            "(containing real + fake news), not FakeNews_Clean_All.csv."
        )
    if verbose:
        print(
            f"Loaded {len(df_all):,} articles (columns: '{text_col}', '{label_col}', "
            f"headline={headline_col!r}, classes={unique_classes}) in {time.time() - t0:.1f}s.",
            flush=True,
        )

    # Split BEFORE multi-length augmentation so the test set has zero leakage
    df_train, df_test = train_test_split(
        df_all, test_size=0.2, random_state=1234, stratify=y_all
    )

    t_aug = time.time()
    train_texts, y_train = _build_multilength_training_data(
        df_train, text_col=text_col, label_col=label_col, headline_col=headline_col
    )
    if verbose:
        print(
            f"Multi-length training set (full articles + tweet-length headlines/leads): "
            f"{len(train_texts):,} samples ({time.time() - t_aug:.1f}s).",
            flush=True,
        )

    t1 = time.time()
    if verbose:
        print(
            "Fitting sublinear TF-IDF vectorizer (float32, up to 50,000 n-gram features) ...",
            flush=True,
        )
    tfidf = _create_tfidf_vectorizer(n_docs=len(train_texts))
    X_train = tfidf.fit_transform(train_texts)
    X_test_body = tfidf.transform(df_test[text_col].astype(str).values)
    y_test = df_test[label_col].astype(int).values

    # Build a held-out tweet-length test set (headlines/leads) to track short-text accuracy
    short_test_texts = [
        (
            str(h).strip()
            if (headline_col and len(str(h).strip()) >= 20)
            else _extract_tweet_lead(b)
        )
        for h, b in zip(
            df_test[headline_col].fillna("") if headline_col else [""] * len(df_test),
            df_test[text_col].astype(str),
        )
    ]
    X_test_short = tfidf.transform(short_test_texts)

    if verbose:
        print(
            f"TF-IDF matrix shape: {X_train.shape} ({time.time() - t1:.1f}s).",
            flush=True,
        )

    metrics = {
        "dataset_rows": int(len(df_all)),
        "augmented_train_rows": int(len(train_texts)),
        "features": int(X_train.shape[1]),
        "models": {},
    }

    joblib.dump(tfidf, VECTORIZER_FILE, compress=3)
    _CACHE["vectorizer"] = tfidf

    rng = np.random.default_rng(1234)
    # Shuffle augmented training rows for fair subsampling & learning curves
    perm = rng.permutation(X_train.shape[0])
    X_train = X_train[perm]
    y_train = y_train[perm]

    for name in ("logistic_regression", "random_forest", "xgboost"):
        ts = time.time()
        if verbose:
            print(f"Training {name} ...", flush=True)
        clf = _create_classifier(name)

        # Cap Random Forest rows to keep memory & training time fast on 500k+ augmented rows
        if name == "random_forest" and X_train.shape[0] > 180000:
            X_fit, y_fit = X_train[:180000], y_train[:180000]
        else:
            X_fit, y_fit = X_train, y_train

        clf.fit(X_fit, y_fit)
        preds_body = clf.predict(X_test_body)
        preds_short = clf.predict(X_test_short)

        f1 = round(float(f1_score(y_test, preds_body, average="macro") * 100), 2)
        acc = round(float(accuracy_score(y_test, preds_body) * 100), 2)
        short_acc = round(float(accuracy_score(y_test, preds_short) * 100), 2)
        metrics["models"][name] = {
            "f1_macro": f1,
            "accuracy": acc,
            "short_text_accuracy": short_acc,
        }
        joblib.dump(clf, MODEL_FILES[name], compress=3)
        _CACHE["models"][name] = clf
        if verbose:
            print(
                f"  -> {name}: Full-Article F1={f1:.2f}%, Acc={acc:.2f}% | "
                f"Short-Text/Tweet Acc={short_acc:.2f}% ({time.time() - ts:.1f}s)",
                flush=True,
            )
        if update_charts:
            # Cap curve sample matrix at 150k rows for fast chart generation on 250k+ datasets
            curve_cap = min(X_fit.shape[0], 150000)
            _save_learning_curve(
                name,
                X_fit[:curve_cap],
                y_fit[:curve_cap],
                X_test_body,
                y_test,
                CHART_FILES[name],
                verbose=verbose,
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


def predict_news_with_proba(model_name, texts):
    """Return (label, real_prob, fake_prob, matched_features) for the first input text."""
    tfidf, model = _ensure_loaded(model_name)
    X_data = tfidf.transform(texts)
    matched = int(X_data.nnz)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_data)[0]
        real_prob = float(probs[0])
        fake_prob = float(probs[1])
        label = 1 if fake_prob >= 0.5 else 0
    else:
        label = 0 if int(model.predict(X_data)[0]) == 0 else 1
        real_prob = 1.0 if label == 0 else 0.0
        fake_prob = 1.0 - real_prob
    return label, real_prob, fake_prob, matched


def predict_news(model_name, texts):
    """Predict whether news text(s) are real (0) or fake (1)."""
    label, _, _, _ = predict_news_with_proba(model_name, texts)
    return label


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
