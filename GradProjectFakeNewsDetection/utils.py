"""Shared paths, data-cleaning helpers, TF-IDF plotting, and cross-validation utilities."""

import inspect
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import shuffle

PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent
CLEANING_DIR = PROJECT_DIR / "Cleaning_The_Data"
SCRAPING_DIR = PROJECT_DIR / "Scraping_Data"
TEMPDATA_DIR = PROJECT_DIR / "tempdata"
DATA_DIR = Path(os.environ.get("FAKE_NEWS_DATA_DIR", PROJECT_DIR / "data"))


def ensure_parent_dir(path):
    """Ensure the parent directory of a file path exists."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    return file_path


def clean_text_series(series, fallback=""):
    """Strip non-ASCII characters and newlines from a pandas text Series safely.

    Avoids pandas 2.x/3.x Copy-on-Write chained-assignment issues and replaces
    missing values (or values that become empty after stripping) with ``fallback``.
    """
    cleaned = series.fillna(fallback).astype(str)
    cleaned = cleaned.str.replace(r"[^\x00-\x7F]+", "", regex=True)
    cleaned = cleaned.str.replace("\n", "", regex=False)
    if fallback:
        cleaned = cleaned.mask(cleaned.str.strip() == "", fallback)
    return cleaned


def create_tfidf_vectorizer(ngram_range=(1, 2), max_df=0.85, min_df=0.01):
    """Create a TfidfVectorizer compatible with modern scikit-learn."""
    return TfidfVectorizer(
        stop_words="english",
        ngram_range=ngram_range,
        max_df=max_df,
        min_df=min_df,
    )


def create_logistic_regression(penalty="l1", max_iter=1000, **kwargs):
    """Create a LogisticRegression classifier compatible with modern scikit-learn.

    Adapts cleanly across scikit-learn 1.x releases: uses ``l1_ratio`` and
    ``solver='auto'`` on scikit-learn 1.10+ (where ``penalty`` and ``liblinear``
    are deprecated/removed), and falls back to ``solver='liblinear'`` for L1 on
    older 1.x versions.
    """
    init_params = inspect.signature(LogisticRegression.__init__).parameters
    default_solver = init_params["solver"].default

    if "l1_ratio" in init_params and init_params["l1_ratio"].default == 0.0:
        l1_ratio = 1.0 if penalty == "l1" else 0.0
        if "solver" not in kwargs:
            kwargs["solver"] = (
                "auto"
                if default_solver == "auto"
                else ("liblinear" if penalty == "l1" else "lbfgs")
            )
        return LogisticRegression(
            l1_ratio=l1_ratio,
            max_iter=max_iter,
            **kwargs,
        )

    if "solver" not in kwargs:
        kwargs["solver"] = "liblinear" if penalty == "l1" else "lbfgs"
    return LogisticRegression(
        penalty=penalty,
        max_iter=max_iter,
        **kwargs,
    )


def get_tfidf_term_scores(feature_names, transformed_matrix):
    """Return dictionary mapping each term to its summed TF-IDF score across documents."""
    totals = np.asarray(transformed_matrix.sum(axis=0)).ravel()
    return dict(zip(feature_names, totals))


def get_sorted_tfidf_scores(term_corpus_dict):
    """Return terms and scores sorted from highest to lowest score."""
    term_names = np.array(list(term_corpus_dict.keys()))
    scores = np.array(list(term_corpus_dict.values()))
    sorted_indices = np.argsort(scores)[::-1]
    return term_names[sorted_indices], scores[sorted_indices]


def get_select_scores(term_corpus_dict, select_terms):
    """Return a list of TF-IDF scores for selected terms (0.0 if absent)."""
    return [float(term_corpus_dict.get(term, 0.0)) for term in select_terms]


def plot_tfidf_scores(
    scores,
    term_names,
    select_scores,
    select_terms,
    n_words=18,
    save_path=None,
    show=True,
):
    """Plot Top N TF-IDF terms alongside selected terms."""
    fig = plt.figure(figsize=(14, 18))

    top_n = min(n_words, len(scores))
    ax1 = fig.add_subplot(221)
    sb.barplot(x=scores[:top_n], y=term_names[:top_n], ax=ax1)
    ax1.set_title(f"TFIDF - Importance of Top {top_n} Terms")
    ax1.set_xlabel("TFIDF Score")

    ax2 = fig.add_subplot(222)
    sb.barplot(x=select_scores, y=select_terms, ax=ax2)
    ax2.set_title(f"TFIDF - Importance of Select {len(select_terms)} Terms")
    ax2.set_xlabel("TFIDF Score")
    ax2.set_ylabel("Selected Terms", fontsize="large")

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(ensure_parent_dir(save_path), bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


class CrossValidation:
    """Provides incremental cross-validation and holdout learning-curve evaluation.

    During cross-validation the metrics accuracy, recall, precision, and F1-score
    are recorded and displayed on four learning curves.
    """

    def __init__(
        self,
        model,
        X_data,
        Y_data,
        X_test=None,
        Y_test=None,
        n_splits=3,
        init_chunk_size=1000000,
        chunk_spacings=100000,
        average="binary",
    ):
        self.X, self.Y = shuffle(X_data, Y_data, random_state=1234)

        self.model = model
        self.n_splits = n_splits
        self.chunk_size = init_chunk_size
        self.chunk_spacings = chunk_spacings

        self.X_train = []
        self.X_test = [] if X_test is None else X_test
        self.Y_train = []
        self.Y_test = [] if Y_test is None else Y_test
        self.X_holdout = []
        self.Y_holdout = []

        self.f1_train = []
        self.f1_test = []
        self.acc_train = []
        self.acc_test = []
        self.pre_train = []
        self.pre_test = []
        self.rec_train = []
        self.rec_test = []

        self.f1_mean_train = []
        self.f1_mean_test = []
        self.acc_mean_train = []
        self.acc_mean_test = []
        self.pre_mean_train = []
        self.pre_mean_test = []
        self.rec_mean_train = []
        self.rec_mean_test = []

        self.training_size = []
        self.averageType = average

    def make_chunks(self):
        """Partition data into chunks for incremental cross-validation."""
        self.N_total = self.X.shape[0]
        if self.chunk_size >= self.N_total:
            self.chunks = [self.N_total]
            self.remainder = 0
            return

        self.chunks = list(np.arange(self.chunk_size, self.N_total, self.chunk_spacings))
        self.remainder = self.N_total - self.chunks[-1]
        if self.remainder > 0:
            self.chunks.append(self.chunks[-1] + self.remainder)

    def train_for_learning_curve(self):
        """StratifiedKFold cross-validate model and record learning-curve metrics."""
        self.make_chunks()
        self.skf = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=1234
        )
        for n_points in self.chunks:
            for train_index, test_index in self.skf.split(
                self.X[:n_points], self.Y[:n_points]
            ):
                self.train_index, self.test_index = train_index, test_index
                self.X_train = self.X[self.train_index]
                self.X_test = self.X[self.test_index]
                self.Y_train = self.Y[self.train_index]
                self.Y_test = self.Y[self.test_index]

                self.model.fit(self.X_train, self.Y_train)
                self.y_pred_train = self.model.predict(self.X_train)
                self.y_pred_test = self.model.predict(self.X_test)
                self.log_metric_scores_()

            self.log_metric_score_means_()
            self.training_size.append(n_points)

    def validate_for_holdout_set(self, X_holdout, Y_holdout):
        """Incrementally fit on training chunks and evaluate against a holdout set."""
        self.X_test = X_holdout
        self.Y_test = Y_holdout

        self.make_chunks()

        for n_points in self.chunks:
            self.X_train = self.X[:n_points]
            self.Y_train = self.Y[:n_points]

            self.model.fit(self.X_train, self.Y_train)
            self.y_pred_train = self.model.predict(self.X_train)
            self.y_pred_test = self.model.predict(self.X_test)
            self.log_metric_scores_()

            self.log_metric_score_means_()
            self.training_size.append(n_points)

    def log_metric_score_means_(self):
        """Record the mean of the four metrics collected during training."""
        self.f1_mean_train.append(float(np.mean(self.f1_train)))
        self.f1_mean_test.append(float(np.mean(self.f1_test)))

        self.acc_mean_train.append(float(np.mean(self.acc_train)))
        self.acc_mean_test.append(float(np.mean(self.acc_test)))

        self.pre_mean_train.append(float(np.mean(self.pre_train)))
        self.pre_mean_test.append(float(np.mean(self.pre_test)))

        self.rec_mean_train.append(float(np.mean(self.rec_train)))
        self.rec_mean_test.append(float(np.mean(self.rec_test)))

        self.reinitialize_metric_lists_()

    def reinitialize_metric_lists_(self):
        """Reinitialize per-iteration metric lists."""
        self.f1_train = []
        self.f1_test = []
        self.acc_train = []
        self.acc_test = []
        self.pre_train = []
        self.pre_test = []
        self.rec_train = []
        self.rec_test = []

    def log_metric_scores_(self):
        """Record the metric scores during each training iteration."""
        self.f1_train.append(
            f1_score(self.Y_train, self.y_pred_train, average=self.averageType, zero_division=0)
        )
        self.acc_train.append(accuracy_score(self.Y_train, self.y_pred_train))
        self.pre_train.append(
            precision_score(self.Y_train, self.y_pred_train, average=self.averageType, zero_division=0)
        )
        self.rec_train.append(
            recall_score(self.Y_train, self.y_pred_train, average=self.averageType, zero_division=0)
        )

        self.f1_test.append(
            f1_score(self.Y_test, self.y_pred_test, average=self.averageType, zero_division=0)
        )
        self.acc_test.append(accuracy_score(self.Y_test, self.y_pred_test))
        self.pre_test.append(
            precision_score(self.Y_test, self.y_pred_test, average=self.averageType, zero_division=0)
        )
        self.rec_test.append(
            recall_score(self.Y_test, self.y_pred_test, average=self.averageType, zero_division=0)
        )

    def plot_learning_curve(self, save_path=None, show=True):
        """Plot F1, accuracy, precision, and recall learning curves."""
        fig = plt.figure(figsize=(17, 12))

        # plot f1 score learning curve
        fig.add_subplot(221)
        plt.title("F1-Score vs. Number of Training Samples")
        plt.plot(self.training_size, self.f1_mean_train, label="Train")
        plt.plot(self.training_size, self.f1_mean_test, label="Test")
        plt.xlabel("Number of Training Samples")
        plt.ylabel("F1-Score")
        plt.legend(loc=4)

        # plot accuracy learning curve
        fig.add_subplot(222)
        plt.title("Accuracy vs. Number of Training Samples")
        plt.plot(self.training_size, self.acc_mean_train, label="Train")
        plt.plot(self.training_size, self.acc_mean_test, label="Test")
        plt.xlabel("Number of Training Samples")
        plt.ylabel("Accuracy")
        plt.legend(loc=4)

        # plot precision learning curve
        fig.add_subplot(223)
        plt.title("Precision Score vs. Number of Training Samples")
        plt.plot(self.training_size, self.pre_mean_train, label="Train")
        plt.plot(self.training_size, self.pre_mean_test, label="Test")
        plt.xlabel("Number of Training Samples")
        plt.ylabel("Precision")
        y_min = max(0.0, min(self.pre_mean_test) - 0.05)
        y_max = min(1.05, max(self.pre_mean_train) + 0.05)
        if y_min < y_max:
            plt.ylim(y_min, y_max)
        plt.legend(loc=4)

        # plot recall learning curve
        fig.add_subplot(224)
        plt.title("Recall vs. Number of Training Samples")
        plt.plot(self.training_size, self.rec_mean_train, label="Train")
        plt.plot(self.training_size, self.rec_mean_test, label="Test")
        plt.xlabel("Number of Training Samples")
        plt.ylabel("Recall")
        plt.legend(loc=4)

        plt.tight_layout()
        if save_path is not None:
            fig.savefig(ensure_parent_dir(save_path), bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig


# Preserve original class name alias for backward compatibility
cross_validation = CrossValidation
