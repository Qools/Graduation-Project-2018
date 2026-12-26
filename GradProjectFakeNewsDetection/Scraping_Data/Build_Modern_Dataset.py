#!/usr/bin/env python3
"""Build a modern, balanced real + fake news dataset (default: 250,000 articles).

Combines:
  1. Live 2026 Guardian & BBC RSS feeds (no API key required)
  2. Optional 2024-2026 Guardian Open Platform API (if a valid GUARDIAN_API_KEY is set)
  3. Fresh 2021-2025 BBC full news articles (RealTimeData/bbc_news_alltime)
  4. Verified multi-source English fake/real news corpora from Hugging Face:
     - davanstrien/WELFake (label 0 = real, 1 = fake)
     - ColinCcz/fake-news-80k (label 1 = real, 0 = fake)
     - GonzaloA/fake_news (label 1 = real, 0 = fake)
     - ErfanMoosaviMonazzah/fake-news-detection-dataset-English (label 1 = real, 0 = fake)
     - andyP/fake_news_en_opensources (streamed OpenSources fake/conspiracy/junksci/reliable)
     - Optional gated 2024 Elections dataset when HF_TOKEN is set

Output schema is directly compatible with FakeNews/run.py --retrain:
  headline, body, fakeness (0 = real, 1 = fake), source, pub_date
"""

import argparse
import gc
import hashlib
import html
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow as pa
import requests
from datasets import load_dataset

# Prevent pyarrow background I/O prefetch threads from racing Python shutdown on early stream breaks
pa.set_io_thread_count(1)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_OUTPUT = REPO_ROOT / "FakeNews" / "Complete_DataSet_Clean.csv"
GUARDIAN_KEY_FILE = Path(__file__).resolve().parent / "Guardian_API_KEY.txt"
GUARDIAN_API_ENDPOINT = "https://content.guardianapis.com/search"

RSS_FEEDS = [
    ("guardian_rss", "https://www.theguardian.com/world/rss"),
    ("guardian_rss", "https://www.theguardian.com/us-news/rss"),
    ("guardian_rss", "https://www.theguardian.com/uk-news/rss"),
    ("guardian_rss", "https://www.theguardian.com/politics/rss"),
    ("guardian_rss", "https://www.theguardian.com/business/rss"),
    ("guardian_rss", "https://www.theguardian.com/technology/rss"),
    ("guardian_rss", "https://www.theguardian.com/science/rss"),
    ("bbc_rss", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    ("bbc_rss", "https://feeds.bbci.co.uk/news/uk/rss.xml"),
    ("bbc_rss", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    ("bbc_rss", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
    ("bbc_rss", "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml"),
]

# Monthly configs available on RealTimeData/bbc_news_alltime (newest first)
BBC_MONTHS = [
    f"{year}-{month:02d}"
    for year in range(2025, 2019, -1)
    for month in range(12, 0, -1)
    if not (year == 2025 and month > 6)
]

# Exclude partisan 'bias' / 'political' opinion domains from fake news so
# legitimate political news tweets are not mislabeled as fake.
FAKE_OPENSOURCES_TYPES = {
    "fake",
    "conspiracy",
    "junksci",
    "unreliable",
    "rumor",
    "clickbait",
    "satire",
}

_TAG_RE = re.compile(r"<[^>]+>")
_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]+")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text):
    """Strip HTML tags, non-ASCII characters, and collapse whitespace."""
    if text is None:
        return ""
    s = html.unescape(str(text))
    s = _TAG_RE.sub(" ", s)
    s = _NON_ASCII_RE.sub(" ", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


class BalancedCollector:
    """Collects deduplicated, length-filtered articles up to target real & fake quotas."""

    def __init__(self, target_per_class, min_body_chars=80):
        self.target_per_class = target_per_class
        self.min_body_chars = min_body_chars
        self.rows = []
        self.counts = {0: 0, 1: 0}
        self.source_counts = Counter()
        self._seen_hashes = set()

    @property
    def done(self):
        return (
            self.counts[0] >= self.target_per_class
            and self.counts[1] >= self.target_per_class
        )

    def needs(self, label):
        return self.counts[label] < self.target_per_class

    def remaining(self, label):
        return max(0, self.target_per_class - self.counts[label])

    def add(self, headline, body, fakeness, source, pub_date=""):
        label = int(fakeness)
        if label not in (0, 1) or not self.needs(label):
            return False

        clean_body = clean_text(body)
        if len(clean_body) < self.min_body_chars:
            return False

        clean_head = clean_text(headline)
        if not clean_head:
            clean_head = clean_body[:120]

        dedup_key = hashlib.md5(clean_body[:400].lower().encode("utf-8")).digest()
        if dedup_key in self._seen_hashes:
            return False

        self._seen_hashes.add(dedup_key)
        self.rows.append(
            {
                "headline": clean_head,
                "body": clean_body,
                "fakeness": label,
                "source": source,
                "pub_date": str(pub_date or ""),
            }
        )
        self.counts[label] += 1
        self.source_counts[(source, label)] += 1
        return True


def collect_rss_real_news(collector):
    """Fetch fresh live 2026 articles from Guardian and BBC RSS feeds (no API key)."""
    print("[1/5] Fetching fresh live articles from Guardian & BBC RSS feeds ...", flush=True)
    added = 0
    headers = {"User-Agent": "FakeNewsResearchDatasetBuilder/2.0"}
    for source, url in RSS_FEEDS:
        if not collector.needs(0):
            break
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code != 200:
                continue
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item"):
                title = item.findtext("title") or ""
                desc = item.findtext("description") or ""
                pub_date = item.findtext("pubDate") or ""
                body = f"{title}. {desc}"
                if collector.add(title, body, 0, source, pub_date):
                    added += 1
        except Exception as exc:
            print(f"  Skipping RSS {url}: {exc}", flush=True)
    print(f"  Added {added:,} fresh RSS real-news articles.", flush=True)


def collect_guardian_api_real_news(collector, api_key=None, max_articles=20000, from_date="2024-01-01"):
    """Fetch 2024-2026 full Guardian articles if a valid Guardian API key is available."""
    key = (api_key or os.environ.get("GUARDIAN_API_KEY", "")).strip()
    if not key and GUARDIAN_KEY_FILE.exists():
        key = GUARDIAN_KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        print("[2/5] No Guardian API key provided; skipping Guardian API.", flush=True)
        return

    target = min(max_articles, collector.remaining(0))
    if target <= 0:
        return

    print(
        f"[2/5] Querying The Guardian API (from {from_date}, target up to {target:,} articles) ...",
        flush=True,
    )
    sections = "world|us-news|uk-news|politics|business|technology|science|environment"
    added = 0
    page = 1
    total_pages = 1
    while added < target and page <= total_pages and page <= 190:
        params = {
            "from-date": from_date,
            "section": sections,
            "order-by": "newest",
            "show-fields": "headline,bodyText",
            "page-size": 200,
            "page": page,
            "api-key": key,
        }
        try:
            resp = requests.get(GUARDIAN_API_ENDPOINT, params=params, timeout=20)
        except requests.RequestException as exc:
            print(f"  Guardian API network error on page {page}: {exc}", flush=True)
            break

        if resp.status_code == 401:
            print(
                "  Guardian API returned HTTP 401 (key expired/invalid). "
                "Get a free key at https://open-platform.theguardian.com/access/ "
                "and set GUARDIAN_API_KEY. Continuing with other sources ...",
                flush=True,
            )
            break
        if resp.status_code == 429:
            print(f"  Guardian API rate-limited after {added:,} articles; continuing.", flush=True)
            break
        if resp.status_code != 200:
            print(f"  Guardian API HTTP {resp.status_code} on page {page}; stopping Guardian step.", flush=True)
            break

        payload = resp.json().get("response", {})
        total_pages = int(payload.get("pages", 1))
        for item in payload.get("results", []):
            fields = item.get("fields") or {}
            if collector.add(
                fields.get("headline") or item.get("webTitle", ""),
                fields.get("bodyText", ""),
                0,
                "guardian_api_2024_2026",
                item.get("webPublicationDate", ""),
            ):
                added += 1
                if added >= target:
                    break
        page += 1
        time.sleep(0.25)

    print(f"  Added {added:,} fresh Guardian API articles.", flush=True)


def collect_bbc_alltime_real_news(collector, max_bbc_articles):
    """Stream fresh 2020-2025 BBC News articles from RealTimeData/bbc_news_alltime."""
    target = min(max_bbc_articles, collector.remaining(0))
    if target <= 0:
        return

    print(
        f"[3/5] Streaming fresh 2020-2025 BBC full articles (RealTimeData/bbc_news_alltime, cap={target:,}) ...",
        flush=True,
    )
    added = 0
    for month in BBC_MONTHS:
        if added >= target or not collector.needs(0):
            break
        try:
            ds = load_dataset("RealTimeData/bbc_news_alltime", month, split="train", streaming=True)
            it = iter(ds)
            try:
                for row in it:
                    if added >= target or not collector.needs(0):
                        break
                    if collector.add(
                        row.get("title", ""),
                        row.get("content", ""),
                        0,
                        "bbc_2020_2025",
                        row.get("published_date", month),
                    ):
                        added += 1
            finally:
                if hasattr(it, "close"):
                    it.close()
                del it, ds
        except Exception as exc:
            print(f"  Skipping BBC month {month}: {exc}", flush=True)
        if added and added % 10000 < 3000:
            print(f"  ... BBC real articles collected so far: {added:,} (through {month})", flush=True)

    gc.collect()
    print(f"  Added {added:,} fresh BBC (2020-2025) real-news articles.", flush=True)


def _stream_hf_binary_dataset(
    collector,
    dataset_name,
    splits,
    text_field,
    title_field,
    label_field,
    fake_label_value,
    source_tag,
    date_field=None,
    token=None,
):
    if collector.done:
        return
    added_real = 0
    added_fake = 0
    for split in splits:
        if collector.done:
            break
        try:
            kwargs = {"split": split, "streaming": True}
            if token:
                kwargs["token"] = token
            ds = load_dataset(dataset_name, **kwargs)
            it = iter(ds)
            try:
                for row in it:
                    if collector.done:
                        break
                    raw_label = row.get(label_field)
                    if raw_label is None:
                        continue
                    try:
                        fakeness = 1 if int(raw_label) == fake_label_value else 0
                    except (ValueError, TypeError):
                        continue
                    if not collector.needs(fakeness):
                        continue

                    body = row.get(text_field, "")
                    title = row.get(title_field, "") if title_field else ""
                    pub_date = row.get(date_field, "") if date_field else ""
                    if collector.add(title, body, fakeness, source_tag, pub_date):
                        if fakeness == 0:
                            added_real += 1
                        else:
                            added_fake += 1
            finally:
                if hasattr(it, "close"):
                    it.close()
                del it, ds
        except Exception as exc:
            print(f"  Skipping {dataset_name} ({split}): {exc}", flush=True)

    gc.collect()
    print(
        f"  {source_tag}: +{added_real:,} real, +{added_fake:,} fake "
        f"(totals: real={collector.counts[0]:,}, fake={collector.counts[1]:,})",
        flush=True,
    )


def collect_hf_benchmarks(collector, hf_token=None):
    """Collect balanced real & fake articles from verified Hugging Face benchmarks."""
    print("[4/5] Streaming verified Hugging Face real/fake news benchmarks ...", flush=True)

    # Optional gated 2024 Elections dataset when HF_TOKEN is available
    token = (hf_token or os.environ.get("HF_TOKEN", "")).strip() or None
    if token:
        _stream_hf_binary_dataset(
            collector,
            dataset_name="newsmediabias/fake_news_elections_labelled_data",
            splits=["train"],
            text_field="text",
            title_field=None,
            label_field="label",
            fake_label_value=1,
            source_tag="elections_2024",
            token=token,
        )

    # davanstrien/WELFake: verified live rows -> 0 = REAL, 1 = FAKE
    _stream_hf_binary_dataset(
        collector,
        dataset_name="davanstrien/WELFake",
        splits=["train"],
        text_field="text",
        title_field="title",
        label_field="label",
        fake_label_value=1,
        source_tag="welfake",
        token=token,
    )

    # ColinCcz/fake-news-80k: verified live rows -> 1 = REAL, 0 = FAKE
    _stream_hf_binary_dataset(
        collector,
        dataset_name="ColinCcz/fake-news-80k",
        splits=["train", "test", "valididation"],
        text_field="statement",
        title_field=None,
        label_field="label",
        fake_label_value=0,
        source_tag="fakenews_80k",
        token=token,
    )

    # GonzaloA/fake_news: verified live rows -> 1 = REAL, 0 = FAKE
    _stream_hf_binary_dataset(
        collector,
        dataset_name="GonzaloA/fake_news",
        splits=["train", "validation", "test"],
        text_field="text",
        title_field="title",
        label_field="label",
        fake_label_value=0,
        source_tag="gonzaloa_fakenews",
        token=token,
    )

    # ErfanMoosaviMonazzah/fake-news-detection-dataset-English: verified -> 1 = REAL, 0 = FAKE
    _stream_hf_binary_dataset(
        collector,
        dataset_name="ErfanMoosaviMonazzah/fake-news-detection-dataset-English",
        splits=["train", "validation", "test"],
        text_field="text",
        title_field="title",
        label_field="label",
        fake_label_value=0,
        source_tag="erfan_isot_en",
        date_field="date",
        token=token,
    )


def collect_opensources_topup(collector):
    """Stream OpenSources fake/conspiracy/junksci/reliable articles to finish exact quota."""
    if collector.done:
        return

    print(
        f"[5/5] Streaming OpenSources reservoir to complete exact quota "
        f"(remaining real={collector.remaining(0):,}, fake={collector.remaining(1):,}) ...",
        flush=True,
    )
    added_real = 0
    added_fake = 0
    seen = 0
    try:
        ds = load_dataset("andyP/fake_news_en_opensources", split="train", streaming=True)
        it = iter(ds)
        try:
            for row in it:
                if collector.done:
                    break
                seen += 1
                article_type = str(row.get("type") or "").strip().lower()
                if article_type in FAKE_OPENSOURCES_TYPES:
                    label = 1
                elif article_type == "reliable":
                    label = 0
                else:
                    continue

                if not collector.needs(label):
                    continue

                if collector.add(
                    row.get("title", ""),
                    row.get("content", ""),
                    label,
                    f"opensources_{article_type}",
                    row.get("scraped_at", ""),
                ):
                    if label == 0:
                        added_real += 1
                    else:
                        added_fake += 1
                    total_added = added_real + added_fake
                    if total_added % 20000 == 0:
                        print(
                            f"  ... scanned {seen:,} rows -> totals: "
                            f"real={collector.counts[0]:,}, fake={collector.counts[1]:,}",
                            flush=True,
                        )
        finally:
            if hasattr(it, "close"):
                it.close()
            del it, ds
    except Exception as exc:
        print(f"  OpenSources stream stopped early: {exc}", flush=True)

    gc.collect()

    print(
        f"  OpenSources top-up: +{added_real:,} real, +{added_fake:,} fake "
        f"(final: real={collector.counts[0]:,}, fake={collector.counts[1]:,})",
        flush=True,
    )


def build_modern_dataset(
    total_articles=250000,
    output_csv=DEFAULT_OUTPUT,
    guardian_api_key=None,
    guardian_target=20000,
    bbc_share=0.5,
    hf_token=None,
    skip_rss=False,
    skip_guardian_api=False,
):
    t0 = time.time()
    target_per_class = total_articles // 2
    collector = BalancedCollector(target_per_class=target_per_class)

    print(
        f"Building modern balanced dataset: {total_articles:,} articles "
        f"({target_per_class:,} real + {target_per_class:,} fake)",
        flush=True,
    )

    if not skip_rss:
        collect_rss_real_news(collector)

    if not skip_guardian_api:
        collect_guardian_api_real_news(
            collector, api_key=guardian_api_key, max_articles=guardian_target
        )

    bbc_cap = int(target_per_class * bbc_share)
    collect_bbc_alltime_real_news(collector, max_bbc_articles=bbc_cap)
    collect_hf_benchmarks(collector, hf_token=hf_token)
    collect_opensources_topup(collector)

    # If BBC cap left real news slightly short after OpenSources, top up from remaining BBC months
    if collector.needs(0):
        collect_bbc_alltime_real_news(collector, max_bbc_articles=collector.remaining(0))

    df = pd.DataFrame(collector.rows)
    if df.empty:
        raise RuntimeError("No articles were collected; check your internet connection.")

    # Shuffle reproducibly
    df = df.sample(frac=1.0, random_state=1234).reset_index(drop=True)

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print("\n=== Dataset Build Summary ===", flush=True)
    print(f"Output file : {out_path} ({size_mb:.1f} MB)", flush=True)
    print(f"Total rows  : {len(df):,} (elapsed {time.time() - t0:.1f}s)", flush=True)
    print(f"Real (0)    : {collector.counts[0]:,}", flush=True)
    print(f"Fake (1)    : {collector.counts[1]:,}", flush=True)
    print("Source breakdown:", flush=True)
    for (src, lbl), cnt in collector.source_counts.most_common():
        kind = "REAL" if lbl == 0 else "FAKE"
        print(f"  {src:28} [{kind}] : {cnt:,}", flush=True)

    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Build a modern, balanced real + fake news dataset (default 250,000 articles)."
    )
    parser.add_argument(
        "--total",
        type=int,
        default=250000,
        help="Total balanced articles to collect (default: 250000 = 125k real + 125k fake).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output CSV path (default: FakeNews/Complete_DataSet_Clean.csv).",
    )
    parser.add_argument(
        "--guardian-api-key",
        default=None,
        help="Optional Guardian Open Platform API key for 2024-2026 articles.",
    )
    parser.add_argument(
        "--guardian-target",
        type=int,
        default=20000,
        help="Max Guardian API articles to fetch when a valid API key is supplied.",
    )
    parser.add_argument(
        "--bbc-share",
        type=float,
        default=0.5,
        help="Max fraction of real-news quota filled from 2020-2025 BBC articles (default: 0.5).",
    )
    parser.add_argument("--hf-token", default=None, help="Optional Hugging Face token.")
    parser.add_argument("--skip-rss", action="store_true")
    parser.add_argument("--skip-guardian-api", action="store_true")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Automatically retrain Logistic Regression, Random Forest, and XGBoost after building.",
    )
    parser.add_argument(
        "--update-charts",
        action="store_true",
        help="Regenerate the 3 learning curve PNGs in FakeNews/FakeNewsDetection/static/ during --retrain.",
    )
    args = parser.parse_args()

    out_path = build_modern_dataset(
        total_articles=args.total,
        output_csv=args.output,
        guardian_api_key=args.guardian_api_key,
        guardian_target=args.guardian_target,
        bbc_share=args.bbc_share,
        hf_token=args.hf_token,
        skip_rss=args.skip_rss,
        skip_guardian_api=args.skip_guardian_api,
    )

    if args.retrain:
        sys.path.insert(0, str(REPO_ROOT / "FakeNews"))
        from FakeNewsDetection.Classifiers.model_store import train_and_save_all

        print("\nStarting model training on newly built dataset ...", flush=True)
        train_and_save_all(
            dataset_csv=out_path,
            verbose=True,
            update_charts=args.update_charts,
        )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Avoid pyarrow/datasets background streaming reader GIL crash on interpreter teardown
    os._exit(0)
