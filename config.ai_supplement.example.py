"""
Supplementary V2 crawl for the AI-attitudes paper (see ai_keywords.py).

Searches the V2-added keywords and excludes the V1 keywords that co-occur with them
(apart from ~88 tweets over all dates, removed by id dedup, every returned tweet is one
the V1 crawl did not return). Each date's walk goes back past the time where the V1
crawl's window started (WINDOW_STARTS) and stops only after WINDOW_STOP_CONFIRMATIONS
consecutive responses are entirely older than it (see WindowStopTracker), or at the
call cap. Tweets older than the window start are kept in the raw files and cut when
merging, so the final data covers the same time range as V1.

Setup on google-server:
    cp config.ai_supplement.example.py configs/ai_supplement.date.py
    python compute_since_times.py run --output /mnt/disk-ccc-covid3-llm/twitterapi-io/supplement_v2/since_times.json
    python date_tweet_crawler.py test  --topic configs/ai_supplement.date.py   # 1 call each for 2 dates
    python date_tweet_crawler.py crawl20 --topic configs/ai_supplement.date.py
"""

import json
import sys

from ai_keywords import QUERY_EXCLUDE_V2, QUERY_WORDS_V2
from config import API_KEY, API_URL  # reuse the main config's key; never copy it here

TWEETS_PER_DATE = 10000
TWEETS_PER_PAGE = 20
CALLS_PER_DATE = TWEETS_PER_DATE // TWEETS_PER_PAGE

BASE_FOLDER = "/mnt/disk-ccc-covid3-llm/twitterapi-io/supplement_v2"
STATE_FILE = f"{BASE_FOLDER}/crawler_state.json"
LOG_FILE = f"{BASE_FOLDER}/tweet_crawler.log"
DATA_DIR = f"{BASE_FOLDER}/tweet_data"
TEST_OUTPUT_FILE = f"{BASE_FOLDER}/test.jsonl"

KEYWORDS = QUERY_WORDS_V2
EXCLUDE_KEYWORDS = QUERY_EXCLUDE_V2

# Stop rule only; the query itself keeps the whole-day since:/until: bounds
with open(f"{BASE_FOLDER}/since_times.json") as f:
    WINDOW_STARTS = json.load(f)
WINDOW_STOP_CONFIRMATIONS = 3

# Same dates as the V1 crawl
START_DATE = "2024-03-01"
END_DATE = "2025-03-20"
TARGET_DAYS = [1, 10, 20]
LANGUAGE = "en"
QUERY_TYPE = "Latest"
REQUEST_DELAY = 0.01

# twitterapi.io returns 400 for queries over 512 characters; check before spending calls
MAX_QUERY_LENGTH = 512


def _check_query_lengths():
    from date_tweet_crawler import build_query

    this = sys.modules[__name__]
    for date in WINDOW_STARTS:
        for max_id in (None, "9" * 19):
            n = len(build_query(KEYWORDS, date, this, max_id=max_id))
            if n > MAX_QUERY_LENGTH:
                raise ValueError(f"query for {date} is {n} chars > {MAX_QUERY_LENGTH}")


_check_query_lengths()
