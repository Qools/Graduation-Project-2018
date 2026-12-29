#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from GradProjectFakeNewsDetection.utils import DATA_DIR, ensure_parent_dir

FAKE_DROP_COLUMNS = [
    "Unnamed: 0",
    "ord_in_thread",
    "language",
    "crawled",
    "site_url",
    "country",
    "thread_title",
    "spam_score",
    "replies_count",
    "participants_count",
    "likes",
    "comments",
    "shares",
    "type",
]
NYT_DROP_COLUMNS = ["Unnamed: 0", "word_count"]
GUARDIAN_DROP_COLUMNS = [
    "Unnamed: 0",
    "apiUrl",
    "fields",
    "isHosted",
    "pillarId",
    "pillarName",
    "sectionId",
    "sectionName",
    "type",
    "webTitle",
    "webUrl",
]


def combine_and_clean_datasets(
    nyt_csv=DATA_DIR / "NYT_Combined_Clean_APR_4_No_Slash.csv",
    guardian_csv=DATA_DIR / "Clean_TheGuardian_Combined_No_Slash.csv",
    fake_csv=DATA_DIR / "FakeNews_Clean_All.csv",
    output_csv=DATA_DIR / "Complete_DataSet_Clean.csv",
):
    # Reading NYT dataset
    df_nyt = pd.read_csv(nyt_csv)

    # Adding label to real news to the dataset and showing the column names
    df_nyt["fakeness"] = 0
    print("NYT columns:", df_nyt.columns)

    # Reading The Guardian dataset
    df_tguard = pd.read_csv(guardian_csv)

    # Adding label to real news to the dataset and showing the column names
    df_tguard["fakeness"] = 0
    print("Guardian columns:", df_tguard.columns)

    # Reading Fake News dataset (fakeness label = 1 is already present)
    df_fake = pd.read_csv(fake_csv)
    if "fakeness" not in df_fake.columns:
        df_fake["fakeness"] = 1
    print("Fake columns:", df_fake.columns)

    # Standardizing column names before concatenation
    df_tguard = df_tguard.rename(
        columns={"bodyText": "body", "webPublicationDate": "pub_date"}
    )
    df_nyt = df_nyt.rename(columns={"head_clean": "headline", "_id": "id"})
    df_fake = df_fake.rename(
        columns={"text": "body", "title": "headline", "uuid": "id", "published": "pub_date"}
    )
    print(df_fake.columns, df_nyt.columns, df_tguard.columns)

    # Dropping unnecessary columns
    df_fake = df_fake.drop(FAKE_DROP_COLUMNS, axis=1, errors="ignore")
    df_nyt = df_nyt.drop(NYT_DROP_COLUMNS, axis=1, errors="ignore")
    df_tguard = df_tguard.drop(GUARDIAN_DROP_COLUMNS, axis=1, errors="ignore")

    # Overview for data
    print(df_fake.head())
    print(df_nyt.head())
    print(df_tguard.head())

    # Concatenate the datasets (pd.concat replaces removed DataFrame.append in pandas 2+)
    df_all = pd.concat([df_fake, df_tguard, df_nyt], ignore_index=True)

    # Dropping NaN values and printing dataset summary
    df_all = df_all.dropna(subset=["body", "headline", "fakeness"]).reset_index(drop=True)
    print("Combined shape:", df_all.shape)
    df_all.info()
    print(df_all.head())

    out_path = ensure_parent_dir(output_csv)
    df_all.to_csv(out_path, index=False)
    print(f"Saved combined dataset to {out_path}")
    return df_all


def main():
    parser = argparse.ArgumentParser(
        description="Combine cleaned NYT, Guardian, and Kaggle fake news datasets."
    )
    parser.add_argument(
        "--nyt", type=Path, default=DATA_DIR / "NYT_Combined_Clean_APR_4_No_Slash.csv"
    )
    parser.add_argument(
        "--guardian", type=Path, default=DATA_DIR / "Clean_TheGuardian_Combined_No_Slash.csv"
    )
    parser.add_argument("--fake", type=Path, default=DATA_DIR / "FakeNews_Clean_All.csv")
    parser.add_argument(
        "--output", type=Path, default=DATA_DIR / "Complete_DataSet_Clean.csv"
    )
    args = parser.parse_args()

    combine_and_clean_datasets(
        nyt_csv=args.nyt,
        guardian_csv=args.guardian,
        fake_csv=args.fake,
        output_csv=args.output,
    )


if __name__ == "__main__":
    main()
