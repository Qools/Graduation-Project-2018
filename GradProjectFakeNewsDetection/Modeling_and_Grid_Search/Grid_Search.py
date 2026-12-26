import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from GradProjectFakeNewsDetection.utils import (
    DATA_DIR,
    create_logistic_regression,
    create_tfidf_vectorizer,
)


def run_grid_search(
    dataset_csv=DATA_DIR / "Complete_DataSet_Clean.csv",
    feature_column="body",
    ngram_ranges=((1, 1), (1, 2)),
    max_dfs=(0.75, 0.85),
    min_dfs=(0.01, 0.1),
    penalties=("l1",),
):
    df_all = pd.read_csv(dataset_csv)

    # Assigning predictors and target values
    X_text = df_all[feature_column].fillna("").astype(str).values
    y = df_all["fakeness"].values

    f1_sc_lst = []
    acc_lst = []
    results = []

    for penalt in penalties:
        for gram in ngram_ranges:
            for mx_df in max_dfs:
                for mn_df in min_dfs:
                    print(
                        f"For the parameters of\nmax_df={mx_df} min_df={mn_df}\n"
                        f"ngram_range={gram} penalty={penalt}"
                    )
                    tfidf = create_tfidf_vectorizer(
                        ngram_range=gram, max_df=mx_df, min_df=mn_df
                    )
                    X_tfidf = tfidf.fit_transform(X_text)

                    X_train, X_test, y_train, y_test = train_test_split(
                        X_tfidf, y, test_size=0.2, random_state=1234
                    )

                    lr = create_logistic_regression(penalty=penalt)
                    lr.fit(X_train, y_train)
                    y_pred = lr.predict(X_test)

                    f1 = f1_score(y_test, y_pred, average="macro") * 100
                    acc = accuracy_score(y_test, y_pred) * 100
                    print("Logistic Regression F1 and Accuracy Scores:\n")
                    print(f"F1 score {f1:.4f}%")
                    print(f"Accuracy score {acc:.4f}%\n")

                    f1_sc_lst.append(f1)
                    acc_lst.append(acc)
                    results.append(
                        {
                            "penalty": penalt,
                            "ngram_range": gram,
                            "max_df": mx_df,
                            "min_df": mn_df,
                            "f1_macro": f1,
                            "accuracy": acc,
                        }
                    )

    f1_sc_lst.sort()
    acc_lst.sort()
    return results, f1_sc_lst, acc_lst


def main():
    parser = argparse.ArgumentParser(
        description="Grid search TF-IDF and Logistic Regression hyperparameters."
    )
    parser.add_argument(
        "--input", type=Path, default=DATA_DIR / "Complete_DataSet_Clean.csv"
    )
    parser.add_argument("--feature-column", choices=["body", "headline"], default="body")
    args = parser.parse_args()

    run_grid_search(dataset_csv=args.input, feature_column=args.feature_column)


if __name__ == "__main__":
    main()