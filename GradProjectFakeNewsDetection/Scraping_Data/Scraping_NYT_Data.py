import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import pymongo
from pymongo.errors import PyMongoError
import requests
from bs4 import BeautifulSoup
from dateutil.relativedelta import relativedelta

# Url for NYT dev api
NYT_URL = "https://api.nytimes.com/svc/search/v2/articlesearch.json"
DEFAULT_API_KEY_PATH = Path(__file__).resolve().parent / "NYT_API_KEY.txt"


def load_api_key(api_key_path=DEFAULT_API_KEY_PATH):
    """Load the NYT API key from the NYT_API_KEY env var or key file."""
    env_key = os.environ.get("NYT_API_KEY", "").strip()
    if env_key:
        return env_key
    key_file = Path(api_key_path)
    if key_file.exists():
        return key_file.read_text(encoding="utf-8").strip()
    raise RuntimeError(
        f"NYT API key not found. Set NYT_API_KEY or create {key_file}."
    )


def init_mongo_client(mongo_uri=None, db_name="nyt_apr_4", collection_name="articles"):
    # Initiate Mongo client
    uri = mongo_uri or os.environ.get("MONGODB_URI", "mongodb://localhost:27017/")
    client = pymongo.MongoClient(uri)

    # Access database created for these articles
    db = client[db_name]

    # Access articles collection in db and return collection pointer.
    return db[collection_name]


def call_api(url, payload, p=0, timeout=30):
    # Add the 'page' parameter to the payload.
    params = dict(payload)
    params["page"] = p

    # Get the requested url. Error handling for bad requests should be done in
    # the calling function.
    return requests.get(url, params=params, timeout=timeout)


def get_response(r):
    # Parse JSON response
    raw = r.json()

    # Return the meta (hits, etc.) and docs (containing urls'n'stuff) back
    return raw["response"]["meta"], raw["response"]["docs"]


def get_soup(url, timeout=30):
    # Header to be passed in to NYT when scraping article text.
    agent = "DataWrangling/1.1 (http://zipfianacademy.com; class@zipfianacademy.com)"
    headers = {"User-Agent": agent}

    # Wrap in a try-except to prevent a connection error from erroring
    # out the program. Return None if there are any issues.
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
    except requests.RequestException:
        return None

    # Just in case there was a normal error returned. Pass back None.
    if r.status_code != 200:
        return None

    # Return a BeautifulSoup object parsed with Python's built-in html.parser
    return BeautifulSoup(r.text, "html.parser")


def get_body_text(docs):
    # Grab the url from each document, if it exists, then scrape each url for
    # its body text. If we get any errors along the way, continue on to the
    # next document / url to be scraped.
    result = []
    for d in docs:
        # Make a copy of the doc's dictionary
        doc = d.copy()

        # If there's no url (not sure why this happens sometimes) then ditch it
        web_url = doc.get("web_url")
        if not web_url:
            continue

        # Scrape the doc's url, return a soup object with the url's text.
        soup = get_soup(web_url)
        if not soup:
            continue

        # Find all of the paragraphs with the NYT article body class
        # (with fallback for newer NYT page markup).
        body = soup.find_all("p", class_="story-body-text story-content")
        if not body:
            body = soup.select('section[name="articleBody"] p')
        if not body:
            continue

        # Join the resulting body paragraphs' text (returned in a list).
        doc["body"] = "\n".join(x.get_text() for x in body)

        print(web_url)
        result.append(doc)

    return result


def remove_previously_scraped(coll, docs):
    # Check to see if the mongo collection already contains the docs returned
    # from NYT. Return back a list of the ones that aren't in the collection to
    # be scraped.
    new_docs = []
    for doc in docs:
        # Check for the document id in mongo using PyMongo 4+ count_documents.
        if coll.count_documents({"_id": doc["_id"]}, limit=1) == 0:
            new_docs.append(doc)

    if not new_docs:
        return None

    return new_docs


def get_end_date(dt):
    # String-ify the datetime object to YYYYMMDD, which the NYT likes.
    return dt.strftime("%Y%m%d")


def scrape_articles(coll, last_date, api_key, max_pages=199):
    page = 0
    while page <= max_pages:
        print("Page:", page)

        # Request all of the newest articles matching the search term
        payload = {
            "sort": "newest",
            "end_date": get_end_date(last_date),
            "api-key": api_key,
        }

        # Call the API with BaseURL + params and page
        r = call_api(NYT_URL, payload, page)

        # Increment the page before we encounter any potential errors
        page += 1

        # Check to see if the metadata didn't come back. USUALLY happens if
        # page > 100. When it does, reset the whole thing, roll the date back
        # one day, sleep for a couple seconds, then keep going.
        if r.status_code != 200:
            page = 0
            last_date += relativedelta(days=-1)
            print("End Date:", get_end_date(last_date))
            print(r.status_code)
            time.sleep(2)
            continue

        # Get the meta data & documents from the request
        meta, docs = get_response(r)

        # Check if docs are already in the database
        new_docs = remove_previously_scraped(coll, docs)
        if not new_docs:
            continue

        # Grab only the docs that have these tags
        docs_with_body = get_body_text(new_docs)

        for doc in docs_with_body:
            try:
                # Insert each doc into Mongo
                coll.insert_one(doc)
            except PyMongoError:
                # If there's any error writing it in the db, just move along.
                continue


def main():
    parser = argparse.ArgumentParser(description="Scrape New York Times articles into MongoDB.")
    parser.add_argument("--api-key-file", type=Path, default=DEFAULT_API_KEY_PATH)
    parser.add_argument("--mongo-uri", default=None, help="MongoDB connection URI")
    parser.add_argument("--max-pages", type=int, default=199)
    args = parser.parse_args()

    api_key = load_api_key(args.api_key_file)
    articles = init_mongo_client(mongo_uri=args.mongo_uri)

    # Set the initial end date (scraper starts at this date and moves back in
    # time sequentially)
    last_date = datetime.now() + relativedelta(days=-2)

    # Pass the database collection and initial end date into main function
    scrape_articles(articles, last_date, api_key=api_key, max_pages=args.max_pages)


if __name__ == "__main__":
    main()
