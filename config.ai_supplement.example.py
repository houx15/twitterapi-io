"""
Supplementary V2 crawl for the AI-attitudes paper (see ai_keywords.py).

Searches the V2-added keywords, excludes the V1 keywords that co-occur with them, and
starts each date's window where the V1 crawl's window started, so (apart from ~88
tweets over all dates, removed by id dedup) every returned tweet is one the V1 crawl
did not return.

Setup on google-server:
    cp config.ai_supplement.example.py configs/ai_supplement.date.py
    python compute_since_times.py run --output /mnt/disk-ccc-covid3-llm/twitterapi-io/supplement_v2/since_times.json
    python date_tweet_crawler.py test  --topic configs/ai_supplement.date.py   # 1 call each for 2 dates
    python date_tweet_crawler.py crawl --topic configs/ai_supplement.date.py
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
with open(f"{BASE_FOLDER}/since_times.json") as f:
    SINCE_TIMES = json.load(f)

# Same dates as the V1 crawl
START_DATE = "2024-03-01"
END_DATE = "2025-03-20"
TARGET_DAYS = [1, 10, 20]
LANGUAGE = "en"
QUERY_TYPE = "Latest"
REQUEST_DELAY = 0.01

# A date is finished when it reaches the cap, or stalls within WINDOW_START_TOLERANCE_MINUTES
# of its SINCE_TIMES entry, or stalls MAX_EMPTY_ROUNDS crawl20 rounds in a row without
# reaching any older tweet (the API's own end signal alone is not trusted).
WINDOW_START_TOLERANCE_MINUTES = 30
MAX_EMPTY_ROUNDS = 5

# twitterapi.io returns 400 for queries over 512 characters; check before spending calls
MAX_QUERY_LENGTH = 512


def _check_query_lengths():
    from date_tweet_crawler import build_query

    this = sys.modules[__name__]
    for date in SINCE_TIMES:
        for max_id in (None, "9" * 19):
            n = len(build_query(KEYWORDS, date, this, max_id=max_id))
            if n > MAX_QUERY_LENGTH:
                raise ValueError(f"query for {date} is {n} chars > {MAX_QUERY_LENGTH}")


_check_query_lengths()
