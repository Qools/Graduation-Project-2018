import argparse
import sys
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from GradProjectFakeNewsDetection.Training.CombineAndCleanData import (
    combine_and_clean_datasets,
)
from GradProjectFakeNewsDetection.utils import (
    DATA_DIR,
    CrossValidation,
    create_logistic_regression,
    create_tfidf_vectorizer,
)

# Alias kept for backward compatibility
cross_validation = CrossValidation


def _evaluate_model(
    name,
    model,
    X_tfidf,
    y,
    init_chunk_size=5000,
    chunk_spacings=1000,
    cv_folds=None,
    show_plot=True,
    save_path=None,
):
    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=1234
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    f1 = f1_score(y_test, y_pred, average="macro") * 100
    acc = accuracy_score(y_test, y_pred) * 100
    print(f"{name} F1 and Accuracy Scores:\n")
    print(f"F1 score {f1:.4f}%")
    print(f"Accuracy score {acc:.4f}%")

    cv_mean = None
    if cv_folds:
        scores = cross_val_score(model, X_tfidf, y, cv=cv_folds)
        print(scores)
        print(scores.mean())
        cv_mean = float(scores.mean())

    xtrain, xtest, ytrain, ytest = train_test_split(X_tfidf, y, random_state=1234)
    cv = CrossValidation(
        model,
        xtrain,
        ytrain,
        n_splits=5,
        init_chunk_size=init_chunk_size,
        chunk_spacings=chunk_spacings,
        average="binary",
    )
    cv.validate_for_holdout_set(xtest, ytest)
    if show_plot or save_path is not None:
        cv.plot_learning_curve(save_path=save_path, show=show_plot)

    return {"f1_macro": f1, "accuracy": acc, "cv_mean": cv_mean}


def run_full_pipeline(
    nyt_csv=DATA_DIR / "NYT_Combined_Clean_APR_4_No_Slash.csv",
    guardian_csv=DATA_DIR / "Clean_TheGuardian_Combined_No_Slash.csv",
    fake_csv=DATA_DIR / "FakeNews_Clean_All.csv",
    combined_csv=DATA_DIR / "Complete_DataSet_Clean.csv",
    run_grid_search=True,
    init_chunk_size=5000,
    chunk_spacings=1000,
    show_plots=True,
    save_plot_dir=None,
):
    df_all = combine_and_clean_datasets(
        nyt_csv=nyt_csv,
        guardian_csv=guardian_csv,
        fake_csv=fake_csv,
        output_csv=combined_csv,
    )

    X_body_text = df_all["body"].fillna("").astype(str).values
    X_headline_text = df_all["headline"].fillna("").astype(str).values
    y = df_all["fakeness"].values

    if run_grid_search:
        for feature_name, text_values, min_dfs in [
            ("headline", X_headline_text, (0.001, 0.01)),
            ("body", X_body_text, (0.001, 0.01, 0.1, 0.25)),
        ]:
            for penalt in ("l1", "l2"):
                for gram in ((1, 1), (1, 2), (1, 3)):
                    for mx_df in (0.65, 0.75, 0.85, 0.90):
                        for mn_df in min_dfs:
                            if mn_df >= mx_df:
                                continue
                            print(
                                f"[{feature_name}] max_df={mx_df} min_df={mn_df} "
                                f"ngram_range={gram} penalty={penalt}"
                            )
                            tfidf = create_tfidf_vectorizer(
                                ngram_range=gram, max_df=mx_df, min_df=mn_df
                            )
                            X_vec = tfidf.fit_transform(text_values)
                            X_tr, X_te, y_tr, y_te = train_test_split(
                                X_vec, y, test_size=0.2, random_state=1234
                            )
                            lr = create_logistic_regression(penalty=penalt)
                            lr.fit(X_tr, y_tr)
                            y_pred = lr.predict(X_te)
                            print(
                                f"F1 score {f1_score(y_te, y_pred, average='macro') * 100:.4f}%"
                            )
                            print(
                                f"Accuracy score {accuracy_score(y_te, y_pred) * 100:.4f}%\n"
                            )

    tfidf_body = create_tfidf_vectorizer(ngram_range=(1, 2), max_df=0.85, min_df=0.01)
    tfidf_headline = create_tfidf_vectorizer(ngram_range=(1, 2), max_df=0.85, min_df=0.01)
    X_body_tfidf = tfidf_body.fit_transform(X_body_text)
    X_headline_tfidf = tfidf_headline.fit_transform(X_headline_text)

    plot_dir = Path(save_plot_dir) if save_plot_dir is not None else None
    results = {}

    model_specs = [
        ("lr_headline", "Logistic Regression (Headline)", create_logistic_regression("l1"), X_headline_tfidf, 7),
        ("lr_body", "Logistic Regression (Body)", create_logistic_regression("l1"), X_body_tfidf, 7),
        ("rf_headline", "Random Forest (Headline)", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=1234), X_headline_tfidf, 5),
        ("rf_body", "Random Forest (Body)", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=1234), X_body_tfidf, None),
        ("xgb_headline", "XGBoost (Headline)", XGBClassifier(eval_metric="logloss", random_state=1234), X_headline_tfidf, None),
        ("xgb_body", "XGBoost (Body)", XGBClassifier(eval_metric="logloss", random_state=1234), X_body_tfidf, None),
    ]

    for key, label, model, X_mat, folds in model_specs:
        results[key] = _evaluate_model(
            name=label,
            model=model,
            X_tfidf=X_mat,
            y=y,
            init_chunk_size=init_chunk_size,
            chunk_spacings=chunk_spacings,
            cv_folds=folds,
            show_plot=show_plots,
            save_path=plot_dir / f"{key}.png" if plot_dir else None,
        )

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Combine NYT, Guardian, and Kaggle datasets and run full modeling pipeline."
    )
    parser.add_argument("--nyt", type=Path, default=DATA_DIR / "NYT_Combined_Clean_APR_4_No_Slash.csv")
    parser.add_argument("--guardian", type=Path, default=DATA_DIR / "Clean_TheGuardian_Combined_No_Slash.csv")
    parser.add_argument("--fake", type=Path, default=DATA_DIR / "FakeNews_Clean_All.csv")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "Complete_DataSet_Clean.csv")
    parser.add_argument("--skip-grid-search", action="store_true")
    parser.add_argument("--init-chunk-size", type=int, default=5000)
    parser.add_argument("--chunk-spacings", type=int, default=1000)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--save-plot-dir", type=Path, default=None)
    args = parser.parse_args()

    run_full_pipeline(
        nyt_csv=args.nyt,
        guardian_csv=args.guardian,
        fake_csv=args.fake,
        combined_csv=args.output,
        run_grid_search=not args.skip_grid_search,
        init_chunk_size=args.init_chunk_size,
        chunk_spacings=args.chunk_spacings,
        show_plots=not args.no_plot,
        save_plot_dir=args.save_plot_dir,
    )


if __name__ == "__main__":
    main()