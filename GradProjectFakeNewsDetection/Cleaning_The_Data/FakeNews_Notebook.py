import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from GradProjectFakeNewsDetection.utils import (
    CLEANING_DIR,
    DATA_DIR,
    clean_text_series,
    ensure_parent_dir,
    get_select_scores,
    get_sorted_tfidf_scores,
    get_tfidf_term_scores,
    plot_tfidf_scores,
)

SELECT_TERMS = [
    "trump",
    "clinton",
    "islamic",
    "russia",
    "women",
    "obama",
    "men",
    "students",
    "shooting",
    "democrats",
    "republicans",
    "climate",
    "education",
    "environment",
    "tech",
    "minorities",
    "carbon",
    "muslim",
    "ban",
]


def clean_fake_news_dataset(
    input_csv=CLEANING_DIR / "fake.csv",
    output_csv=DATA_DIR / "FakeNews_Clean_All.csv",
    plot=False,
    save_plot=None,
):
    # Reading the dataset that was downloaded from Kaggle.com
    df = pd.read_csv(input_csv)

    # Information about the data
    df.info()
    print(df.head())
    if "language" in df.columns:
        print("Languages:", df["language"].unique())

    # Publication dates
    if "published" in df.columns:
        published = df["published"].dropna()
        if not published.empty:
            print("Latest:", published.max(), "\n\nEarliest:", published.min())

    print("Initial shape:", df.shape)

    # Replacing missing values with "Dummy_Text"/"Dummy_Title" and stripping non-ASCII & newlines
    df["text"] = clean_text_series(df["text"], fallback="Dummy_Text")
    df["title"] = clean_text_series(df["title"], fallback="Dummy_Title")

    # Dropping unnecessary columns
    df = df.drop(
        ["domain_rank", "main_img_url", "Unnamed: 0", "author"],
        axis=1,
        errors="ignore",
    )

    # Dropping NaN values
    df = df.dropna().reset_index(drop=True)

    # After cleaning the data
    df.info()

    # Adding label to the data (1 = fake news)
    df["fakeness"] = 1

    # Saving it for future use
    out_path = ensure_parent_dir(output_csv)
    df.to_csv(out_path, index=False)

    # Re-reading to verify the saved file
    df = pd.read_csv(out_path)
    df.info()

    if plot or save_plot is not None:
        tdf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=50000)
        vectorizer = tdf.fit(df["text"].fillna("").astype(str))
        transformed_title = vectorizer.transform(df["title"].fillna("").astype(str))
        feature_names = tdf.get_feature_names_out()
        term_corpus_dict = get_tfidf_term_scores(feature_names, transformed_title)
        term_names, scores = get_sorted_tfidf_scores(term_corpus_dict)
        select_scores = get_select_scores(term_corpus_dict, SELECT_TERMS)
        plot_tfidf_scores(
            scores,
            term_names,
            select_scores,
            SELECT_TERMS,
            n_words=18,
            save_path=save_plot,
            show=plot,
        )

    return df


def main():
    parser = argparse.ArgumentParser(description="Clean the Kaggle fake news CSV dataset.")
    parser.add_argument("--input", type=Path, default=CLEANING_DIR / "fake.csv")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "FakeNews_Clean_All.csv")
    parser.add_argument("--plot", action="store_true", help="Display TF-IDF term importance plots.")
    parser.add_argument("--save-plot", type=Path, default=None, help="Save TF-IDF plot to an image file.")
    args = parser.parse_args()

    clean_fake_news_dataset(
        input_csv=args.input,
        output_csv=args.output,
        plot=args.plot,
        save_plot=args.save_plot,
    )


if __name__ == "__main__":
    main()
