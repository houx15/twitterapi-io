"""
Supplementary V2 crawl for the AI-attitudes paper (see ai_keywords.py).

Searches the V2-added keywords, excludes every V1 keyword, and starts each date's window
where the V1 crawl's window started, so every returned tweet is one the V1 crawl could
not have returned.

Setup on google-server:
    cp config.ai_supplement.example.py configs/ai_supplement.date.py
    python compute_since_times.py run --output /mnt/disk-ccc-covid3-llm/twitterapi-io/supplement_v2/since_times.json
    python date_tweet_crawler.py test  --topic configs/ai_supplement.date.py   # 1 call each for 2 dates
    python date_tweet_crawler.py crawl --topic configs/ai_supplement.date.py
"""

import json

from ai_keywords import ADDED_V2, KEYWORDS_V1
from config import API_KEY, API_URL  # reuse the main config's key; never copy it here

TWEETS_PER_DATE = 10000
TWEETS_PER_PAGE = 20
CALLS_PER_DATE = TWEETS_PER_DATE // TWEETS_PER_PAGE

BASE_FOLDER = "/mnt/disk-ccc-covid3-llm/twitterapi-io/supplement_v2"
STATE_FILE = f"{BASE_FOLDER}/crawler_state.json"
LOG_FILE = f"{BASE_FOLDER}/tweet_crawler.log"
DATA_DIR = f"{BASE_FOLDER}/tweet_data"
TEST_OUTPUT_FILE = f"{BASE_FOLDER}/test.jsonl"

KEYWORDS = ADDED_V2
EXCLUDE_KEYWORDS = KEYWORDS_V1
with open(f"{BASE_FOLDER}/since_times.json") as f:
    SINCE_TIMES = json.load(f)

# Same dates as the V1 crawl
START_DATE = "2024-03-01"
END_DATE = "2025-03-20"
TARGET_DAYS = [1, 10, 20]
LANGUAGE = "en"
QUERY_TYPE = "Latest"
REQUEST_DELAY = 0.01
