import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from GradProjectFakeNewsDetection.utils import (
    DATA_DIR,
    TEMPDATA_DIR,
    clean_text_series,
    ensure_parent_dir,
)

TARGET_SECTIONS = {"US news", "Business", "Politics", "World news"}


def prepare_guardian_data(
    articles_dir=TEMPDATA_DIR / "articles",
    output_csv=DATA_DIR / "Clean_TheGuardian_Combined_No_Slash.csv",
):
    articles_path = Path(articles_dir)
    json_files = sorted(articles_path.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(
            f"No Guardian article JSON files found in {articles_path}. "
            "Run Scraping_Data/TheGuardian_Scraping_Data.py first or pass --articles-dir."
        )

    # Combining all json files into a single DataFrame
    frames = []
    for count, file_path in enumerate(json_files, start=1):
        df_ = pd.read_json(file_path, encoding="utf-8")
        if not df_.empty:
            frames.append(df_)
        if count % 100 == 0:
            print(f"Processed {count} files -->")

    df = pd.concat(frames, axis=0, ignore_index=True)

    # Extracting bodyText and headline from the nested fields column
    df["bodyText"] = df["fields"].apply(
        lambda field: field.get("bodyText", "") if isinstance(field, dict) else ""
    )
    df["headline"] = df["fields"].apply(
        lambda field: field.get("headline", "") if isinstance(field, dict) else ""
    )

    # Getting rid of empty bodies
    df = df[df["bodyText"] != ""].copy()

    # Filtering articles based on topics
    df = df[df["sectionName"].isin(TARGET_SECTIONS)].reset_index(drop=True)

    # Overview of the DataFrame
    df.info()
    print("Section counts:", Counter(df["sectionName"]))
    print(df.head())
    if "webPublicationDate" in df.columns and not df.empty:
        print(
            "Publication date range:",
            df["webPublicationDate"].min(),
            "to",
            df["webPublicationDate"].max(),
        )

    # Removing non-ASCII characters and newline characters
    df_clean = df.copy()
    df_clean["bodyText"] = clean_text_series(df_clean["bodyText"])
    df_clean["headline"] = clean_text_series(df_clean["headline"])

    # Saving the cleaned data into CSV file
    out_path = ensure_parent_dir(output_csv)
    df_clean.to_csv(out_path, index=False)

    # Reading back to verify the saved CSV
    df_verified = pd.read_csv(out_path)
    df_verified.info()

    lengths = [len(str(item)) for item in df_clean["bodyText"]]
    if lengths:
        min_len = min(lengths)
        max_len = max(lengths)
        total_len = sum(lengths)
    else:
        min_len = max_len = total_len = 0

    print(
        f"Min character count: {min_len}\n"
        f"Max character count: {max_len}\n"
        f"Total character count: {total_len}"
    )
    return df_clean


def main():
    parser = argparse.ArgumentParser(description="Prepare and clean scraped Guardian JSON articles.")
    parser.add_argument("--articles-dir", type=Path, default=TEMPDATA_DIR / "articles")
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "Clean_TheGuardian_Combined_No_Slash.csv",
    )
    args = parser.parse_args()
    prepare_guardian_data(articles_dir=args.articles_dir, output_csv=args.output)


if __name__ == "__main__":
    main()
