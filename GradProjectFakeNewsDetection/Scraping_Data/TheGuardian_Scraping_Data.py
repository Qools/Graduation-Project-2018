import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path

import requests

# Sample URL:
# https://content.guardianapis.com/search?from-date=2016-01-02&
# to-date=2016-01-02&order-by=newest&show-fields=all&page-size=200
# &api-key=your-api-key-goes-here

API_ENDPOINT = "https://content.guardianapis.com/search"
PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ARTICLES_DIR = PROJECT_DIR / "tempdata" / "articles"
DEFAULT_API_KEY_PATH = Path(__file__).resolve().parent / "Guardian_API_KEY.txt"


def load_api_key(api_key_path=DEFAULT_API_KEY_PATH):
    """Load The Guardian API key from the GUARDIAN_API_KEY env var or key file."""
    env_key = os.environ.get("GUARDIAN_API_KEY", "").strip()
    if env_key:
        return env_key
    key_file = Path(api_key_path)
    if key_file.exists():
        return key_file.read_text(encoding="utf-8").strip()
    raise RuntimeError(
        f"Guardian API key not found. Set GUARDIAN_API_KEY or create {key_file}."
    )


def scrape_guardian(
    start_date=date(2017, 5, 1),
    end_date=date(2018, 3, 27),
    articles_dir=DEFAULT_ARTICLES_DIR,
    api_key=None,
    timeout=30,
):
    articles_path = Path(articles_dir)
    articles_path.mkdir(parents=True, exist_ok=True)
    key = api_key or load_api_key()

    my_params = {
        "from-date": "",
        "to-date": "",
        "order-by": "newest",
        "show-fields": "all",
        "page-size": 200,
        "api-key": key,
    }

    # Day iteration between start_date and end_date (inclusive)
    dayrange = range((end_date - start_date).days + 1)
    for daycount in dayrange:
        dt = start_date + timedelta(days=daycount)
        datestr = dt.strftime("%Y-%m-%d")
        fname = articles_path / f"{datestr}.json"
        if not fname.exists():
            # then let's download it
            print("Downloading", datestr)
            all_results = []
            my_params["from-date"] = datestr
            my_params["to-date"] = datestr
            current_page = 1
            total_pages = 1
            while current_page <= total_pages:
                print("...page", current_page)
                my_params["page"] = current_page
                resp = requests.get(API_ENDPOINT, params=my_params, timeout=timeout)
                resp.raise_for_status()
                data = resp.json()
                all_results.extend(data["response"]["results"])
                # if there is more than one page
                current_page += 1
                total_pages = data["response"]["pages"]

            with open(fname, "w", encoding="utf-8") as f:
                print("Writing to", fname)
                # re-serialize it for pretty indentation
                json.dump(all_results, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Download articles from The Guardian API.")
    parser.add_argument("--start-date", type=date.fromisoformat, default=date(2017, 5, 1))
    parser.add_argument("--end-date", type=date.fromisoformat, default=date(2018, 3, 27))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ARTICLES_DIR)
    parser.add_argument("--api-key-file", type=Path, default=DEFAULT_API_KEY_PATH)
    args = parser.parse_args()

    api_key = load_api_key(args.api_key_file)
    scrape_guardian(
        start_date=args.start_date,
        end_date=args.end_date,
        articles_dir=args.output_dir,
        api_key=api_key,
    )


if __name__ == "__main__":
    main()
