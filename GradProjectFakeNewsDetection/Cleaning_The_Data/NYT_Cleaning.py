import argparse
import ast
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from GradProjectFakeNewsDetection.utils import (
    DATA_DIR,
    clean_text_series,
    ensure_parent_dir,
    get_select_scores,
    get_sorted_tfidf_scores,
    get_tfidf_term_scores,
    plot_tfidf_scores,
)

TARGET_SECTIONS = {"World", "U.S.", "Business Day"}
DROP_COLUMNS = [
    "abstract",
    "blog",
    "byline",
    "document_type",
    "multimedia",
    "news_desk",
    "print_page",
    "slideshow_credits",
    "snippet",
    "subsection_name",
    "type_of_material",
    "web_url",
    "source",
    "Unnamed: 0",
]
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


def extract_main_headline(value):
    """Extract the main headline text from a dict or stringified NYT headline field."""
    if isinstance(value, dict):
        return str(value.get("main", ""))
    if pd.isna(value):
        return ""
    text = str(value)
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, dict) and "main" in parsed:
            return str(parsed["main"])
    except (ValueError, SyntaxError):
        pass
    return " ".join(text.replace("'", "").split(",")[0].split(" ")[1:]) or text


def clean_nyt_dataset(
    input_csvs=None,
    output_csv=DATA_DIR / "NYT_Combined_Clean_APR_4_No_Slash.csv",
    plot=False,
    save_plot=None,
):
    if input_csvs is None:
        nyt_dir = DATA_DIR / "nyt_raw"
        input_paths = sorted(nyt_dir.glob("*.csv"))
    else:
        input_paths = [Path(p) for p in input_csvs]

    if not input_paths:
        raise FileNotFoundError(
            f"No NYT CSV files found. Place raw NYT CSVs in {DATA_DIR / 'nyt_raw'} "
            "or pass them via --inputs."
        )

    frames = [pd.read_csv(path) for path in input_paths]
    df_all = pd.concat(frames, axis=0, ignore_index=True)

    # Number of articles in each section
    print("Section counts:", Counter(df_all["section_name"]))

    # Getting only wanted sections
    df_all = df_all[df_all["section_name"].isin(TARGET_SECTIONS)].reset_index(drop=True)
    print("Filtered shape:", df_all.shape)

    # Dropping unwanted columns
    df_all = df_all.drop(DROP_COLUMNS, axis=1, errors="ignore")

    # Getting only needed main headline
    df_all["head_clean"] = df_all["headline"].apply(extract_main_headline)
    df_all = df_all.drop(["headline"], axis=1, errors="ignore")

    # Cleaning body and headline text (non-ASCII and newlines)
    df_all["body"] = clean_text_series(df_all["body"], fallback="Dummy_Text")
    df_all["head_clean"] = clean_text_series(df_all["head_clean"], fallback="Dummy_Title")

    df_all = df_all.dropna().reset_index(drop=True)
    df_all.info()

    # Saving the clean data to CSV file
    out_path = ensure_parent_dir(output_csv)
    df_all.to_csv(out_path, index=False)

    # Compute TF-IDF scores for terms
    tdf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    vectorizer = tdf.fit(df_all["body"].fillna("").astype(str))
    transformed_title = vectorizer.transform(df_all["head_clean"].fillna("").astype(str))

    # List of features created by TF-IDF (modern scikit-learn API)
    feature_names = tdf.get_feature_names_out()
    term_corpus_dict = get_tfidf_term_scores(feature_names, transformed_title)
    print("Number of columns is:", len(term_corpus_dict))

    term_names, scores = get_sorted_tfidf_scores(term_corpus_dict)
    select_scores = get_select_scores(term_corpus_dict, SELECT_TERMS)

    if plot or save_plot is not None:
        plot_tfidf_scores(
            scores,
            term_names,
            select_scores,
            SELECT_TERMS,
            n_words=75,
            save_path=save_plot,
            show=plot,
        )

    return df_all


def main():
    parser = argparse.ArgumentParser(description="Clean and combine scraped NYT article CSV files.")
    parser.add_argument("--inputs", nargs="+", type=Path, default=None, help="Input NYT CSV file paths.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "NYT_Combined_Clean_APR_4_No_Slash.csv",
    )
    parser.add_argument("--plot", action="store_true", help="Display TF-IDF term importance plots.")
    parser.add_argument("--save-plot", type=Path, default=None, help="Save TF-IDF plot to an image file.")
    args = parser.parse_args()

    clean_nyt_dataset(
        input_csvs=args.inputs,
        output_csv=args.output,
        plot=args.plot,
        save_plot=args.save_plot,
    )


if __name__ == "__main__":
    main()