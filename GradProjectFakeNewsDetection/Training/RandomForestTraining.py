import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from GradProjectFakeNewsDetection.utils import (
    DATA_DIR,
    CrossValidation,
    create_tfidf_vectorizer,
)

# Alias kept for backward compatibility
cross_validation = CrossValidation


def train_random_forest(
    dataset_csv=DATA_DIR / "Complete_DataSet_Clean.csv",
    feature_column="body",
    n_estimators=100,
    n_jobs=-1,
    init_chunk_size=5000,
    chunk_spacings=1000,
    show_plot=True,
    save_plot=None,
):
    df_all = pd.read_csv(dataset_csv)

    # Preparing the target and predictors for modeling
    X_text = df_all[feature_column].fillna("").astype(str).values
    y = df_all["fakeness"].values

    tfidf = create_tfidf_vectorizer(ngram_range=(1, 2), max_df=0.85, min_df=0.01)
    X_tfidf = tfidf.fit_transform(X_text)
    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=1234
    )

    ## RANDOM FOREST CLASSIFIER
    rcf_model = RandomForestClassifier(
        n_estimators=n_estimators, n_jobs=n_jobs, random_state=1234
    )
    rcf_model.fit(X_train, y_train)
    y_pred = rcf_model.predict(X_test)

    # Print metrics
    f1 = f1_score(y_test, y_pred, average="macro") * 100
    acc = accuracy_score(y_test, y_pred) * 100
    print("Random Forest F1 and Accuracy Scores:\n")
    print(f"F1 score {f1:.4f}%")
    print(f"Accuracy score {acc:.4f}%")

    xtrain, xtest, ytrain, ytest = train_test_split(X_tfidf, y, random_state=1234)
    cv = CrossValidation(
        rcf_model,
        xtrain,
        ytrain,
        n_splits=5,
        init_chunk_size=init_chunk_size,
        chunk_spacings=chunk_spacings,
        average="binary",
    )
    cv.validate_for_holdout_set(xtest, ytest)
    if show_plot or save_plot is not None:
        cv.plot_learning_curve(save_path=save_plot, show=show_plot)

    return rcf_model, {"f1_macro": f1, "accuracy": acc}


def main():
    parser = argparse.ArgumentParser(description="Train a Random Forest fake news classifier.")
    parser.add_argument(
        "--input", type=Path, default=DATA_DIR / "Complete_DataSet_Clean.csv"
    )
    parser.add_argument("--feature-column", choices=["body", "headline"], default="body")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--init-chunk-size", type=int, default=5000)
    parser.add_argument("--chunk-spacings", type=int, default=1000)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--save-plot", type=Path, default=None)
    args = parser.parse_args()

    train_random_forest(
        dataset_csv=args.input,
        feature_column=args.feature_column,
        n_estimators=args.n_estimators,
        n_jobs=args.n_jobs,
        init_chunk_size=args.init_chunk_size,
        chunk_spacings=args.chunk_spacings,
        show_plot=not args.no_plot,
        save_plot=args.save_plot,
    )


if __name__ == "__main__":
    main()
