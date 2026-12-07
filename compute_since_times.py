"""
Per-date window start of the V1 crawl, for the supplementary V2 crawl.

The V1 crawl paged backward from midnight (queryType=Latest) and stopped at its call
budget, so each date covers [earliest on-date tweet, midnight UTC). The supplementary
crawl must search the same window. This script reads the V1 tweet files and writes
{date: "YYYY-MM-DD_HH:MM:SS_UTC"} for every target date. It fails if any target date has
no V1 file or no on-date tweets, so the supplementary crawl never silently falls back to
a whole-day window.

Usage (on google-server, light: reads createdAt only):
    python compute_since_times.py run --output /mnt/disk-ccc-covid3-llm/twitterapi-io/supplement_v2/since_times.json
"""

import json
from datetime import datetime
from pathlib import Path

import fire

from date_tweet_crawler import generate_dates, load_config

CREATED_AT_FORMAT = "%a %b %d %H:%M:%S +0000 %Y"


def earliest_on_date(path: Path, date: str):
    n_on, n_off, earliest = 0, 0, None
    with open(path) as f:
        for line in f:
            created_at = json.loads(line).get("createdAt")
            if not created_at:
                n_off += 1
                continue
            t = datetime.strptime(created_at, CREATED_AT_FORMAT)
            if t.strftime("%Y-%m-%d") != date:
                n_off += 1
                continue
            n_on += 1
            if earliest is None or t < earliest:
                earliest = t
    return earliest, n_on, n_off


def run(output: str, v1_config: str = "config"):
    """
    Args:
        output: path of the since_times JSON to write (parent folder is created)
        v1_config: config module of the V1 crawl (DATA_DIR, START_DATE, END_DATE, TARGET_DAYS)
    """
    config = load_config(v1_config)
    data_dir = Path(config.DATA_DIR)
    dates = sorted(generate_dates(config))

    since_times, report, problems = {}, {}, []
    for date in dates:
        path = data_dir / f"tweets_{date}.jsonl"
        if not path.exists():
            problems.append(f"{date}: missing {path}")
            continue
        earliest, n_on, n_off = earliest_on_date(path, date)
        if earliest is None:
            problems.append(f"{date}: no on-date tweets in {path}")
            continue
        since_times[date] = earliest.strftime("%Y-%m-%d_%H:%M:%S_UTC")
        report[date] = {"since": since_times[date], "on_date": n_on, "off_date": n_off}
        print(f"{date}  window {earliest:%H:%M:%S}-24:00 UTC  on-date {n_on}  off-date {n_off}")

    if problems:
        raise SystemExit("Not writing since_times:\n  " + "\n  ".join(problems))

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(since_times, f, indent=2)
    with open(output_path.with_name(output_path.stem + "_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {len(since_times)} dates to {output_path}")


if __name__ == "__main__":
    fire.Fire({"run": run})
