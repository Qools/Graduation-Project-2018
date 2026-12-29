import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from GradProjectFakeNewsDetection.utils import (
    DATA_DIR,
    CrossValidation,
    create_logistic_regression,
    create_tfidf_vectorizer,
)

# Alias kept for backward compatibility
cross_validation = CrossValidation


def run_modeling(
    dataset_csv=DATA_DIR / "Complete_DataSet_Clean.csv",
    init_chunk_size=5000,
    chunk_spacings=1000,
    cv_folds=7,
    show_plots=True,
    save_plot_dir=None,
):
    df_all = pd.read_csv(dataset_csv)

    # Preparing the target and predictors for modeling
    X_body_text = df_all["body"].fillna("").astype(str).values
    X_headline_text = df_all["headline"].fillna("").astype(str).values
    y = df_all["fakeness"].values

    tfidf_body = create_tfidf_vectorizer(ngram_range=(1, 2), max_df=0.85, min_df=0.01)
    tfidf_headline = create_tfidf_vectorizer(ngram_range=(1, 2), max_df=0.85, min_df=0.01)

    X_body_tfidf = tfidf_body.fit_transform(X_body_text)
    X_headline_tfidf = tfidf_headline.fit_transform(X_headline_text)

    _ = train_test_split(X_headline_tfidf, y, test_size=0.2, random_state=1234)
    X_body_tfidf_train, X_body_tfidf_test, y_body_train, y_body_test = train_test_split(
        X_body_tfidf, y, test_size=0.2, random_state=1234
    )

    plot_dir = Path(save_plot_dir) if save_plot_dir is not None else None
    metrics = {}

    ## LOGISTIC REGRESSION
    lr_body = create_logistic_regression(penalty="l1")
    lr_body.fit(X_body_tfidf_train, y_body_train)
    y_body_pred = lr_body.predict(X_body_tfidf_test)

    lr_f1 = f1_score(y_body_test, y_body_pred, average="macro") * 100
    lr_acc = accuracy_score(y_body_test, y_body_pred) * 100
    print("Logistic Regression F1 and Accuracy Scores:\n")
    print(f"F1 score {lr_f1:.4f}%")
    print(f"Accuracy score {lr_acc:.4f}%")

    cros_val_list = cross_val_score(lr_body, X_body_tfidf, y, cv=cv_folds)
    print(cros_val_list)
    print(cros_val_list.mean())
    metrics["logistic_regression"] = {
        "f1_macro": lr_f1,
        "accuracy": lr_acc,
        "cv_mean": float(cros_val_list.mean()),
    }

    xtrain, xtest, ytrain, ytest = train_test_split(X_body_tfidf, y, random_state=1234)
    cv = CrossValidation(
        lr_body,
        xtrain,
        ytrain,
        n_splits=5,
        init_chunk_size=init_chunk_size,
        chunk_spacings=chunk_spacings,
        average="binary",
    )
    cv.validate_for_holdout_set(xtest, ytest)
    if show_plots or plot_dir is not None:
        cv.plot_learning_curve(
            save_path=plot_dir / "logistic_regression_body.png" if plot_dir else None,
            show=show_plots,
        )

    ## RANDOM FOREST CLASSIFIER
    rcf_body = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=1234)
    rcf_body.fit(X_body_tfidf_train, y_body_train)
    y_rc_body_pred = rcf_body.predict(X_body_tfidf_test)

    rf_f1 = f1_score(y_body_test, y_rc_body_pred, average="macro") * 100
    rf_acc = accuracy_score(y_body_test, y_rc_body_pred) * 100
    print("Random Forest F1 and Accuracy Scores:\n")
    print(f"F1 score {rf_f1:.4f}%")
    print(f"Accuracy score {rf_acc:.4f}%")
    metrics["random_forest"] = {"f1_macro": rf_f1, "accuracy": rf_acc}

    xtrain, xtest, ytrain, ytest = train_test_split(X_body_tfidf, y, random_state=1234)
    cv = CrossValidation(
        rcf_body,
        xtrain,
        ytrain,
        n_splits=5,
        init_chunk_size=init_chunk_size,
        chunk_spacings=chunk_spacings,
        average="binary",
    )
    cv.validate_for_holdout_set(xtest, ytest)
    if show_plots or plot_dir is not None:
        cv.plot_learning_curve(
            save_path=plot_dir / "random_forest_body.png" if plot_dir else None,
            show=show_plots,
        )

    ## XGBOOST CLASSIFIER
    xgb_body = XGBClassifier(eval_metric="logloss", random_state=1234)
    xgb_body.fit(X_body_tfidf_train, y_body_train)
    y_xgb_body_pred = xgb_body.predict(X_body_tfidf_test)

    xgb_f1 = f1_score(y_body_test, y_xgb_body_pred, average="macro") * 100
    xgb_acc = accuracy_score(y_body_test, y_xgb_body_pred) * 100
    print("XGBoost F1 and Accuracy Scores:\n")
    print(f"F1 score {xgb_f1:.4f}%")
    print(f"Accuracy score {xgb_acc:.4f}%")
    metrics["xgboost"] = {"f1_macro": xgb_f1, "accuracy": xgb_acc}

    xtrain, xtest, ytrain, ytest = train_test_split(X_body_tfidf, y, random_state=1234)
    cv = CrossValidation(
        xgb_body,
        xtrain,
        ytrain,
        n_splits=5,
        init_chunk_size=init_chunk_size,
        chunk_spacings=chunk_spacings,
        average="binary",
    )
    cv.validate_for_holdout_set(xtest, ytest)
    if show_plots or plot_dir is not None:
        cv.plot_learning_curve(
            save_path=plot_dir / "xgboost_body.png" if plot_dir else None,
            show=show_plots,
        )

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Run Logistic Regression, Random Forest, and XGBoost modeling."
    )
    parser.add_argument(
        "--input", type=Path, default=DATA_DIR / "Complete_DataSet_Clean.csv"
    )
    parser.add_argument("--init-chunk-size", type=int, default=5000)
    parser.add_argument("--chunk-spacings", type=int, default=1000)
    parser.add_argument("--cv-folds", type=int, default=7)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--save-plot-dir", type=Path, default=None)
    args = parser.parse_args()

    run_modeling(
        dataset_csv=args.input,
        init_chunk_size=args.init_chunk_size,
        chunk_spacings=args.chunk_spacings,
        cv_folds=args.cv_folds,
        show_plots=not args.no_plot,
        save_plot_dir=args.save_plot_dir,
    )


if __name__ == "__main__":
    main()