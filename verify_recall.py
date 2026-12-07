"""
Independent recall check for the supplementary crawl + gap fill.

Uses a query pattern the gap filler never uses: 10-minute windows (small enough for one
page), each queried twice, over randomly sampled hours of the V1 window. The union of
what these queries return is the reference; recall = share of it present in
tweet_data/ + gapfill/. Reference tweets missing from the data are listed so they can
be inspected.

Usage (google-server):
    python verify_recall.py run --dates 2024-04-20,2025-03-20 --hours_per_date 4
"""

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import fire

import fill_gaps as fg


def run(dates: str, hours_per_date: int = 4, seed: int = 0, repeats: int = 2, base: str = fg.BASE):
    base_path = Path(base)
    since = json.load(open(base_path / "since_times.json"))
    date_list = [str(d) for d in dates] if isinstance(dates, (list, tuple)) else [d.strip() for d in str(dates).split(",")]
    fetch = fg.make_fetch()
    rng = random.Random(seed)
    total_ref = total_hit = 0
    for date in date_list:
        ws = datetime.strptime(since[date], fg.QUERY_TIME_FORMAT)
        we = datetime.strptime(date, "%Y-%m-%d") + timedelta(days=1)
        have = fg.read_tweet_times(
            [base_path / "tweet_data" / f"tweets_{date}.jsonl", base_path / "gapfill" / f"tweets_{date}.jsonl"], date
        )
        slices = fg.make_slices(ws, we)
        sample = sorted(rng.sample(slices, min(hours_per_date, len(slices))))
        query_base = fg.base_query_for(date)
        ref, calls = {}, 0
        for a, b in sample:
            t = a
            while t < b:
                u = min(t + timedelta(minutes=10), b)
                for _ in range(repeats):
                    q = f"{query_base} lang:en since:{fg.qtime(t)} until:{fg.qtime(u)}"
                    for tw in fetch(q):
                        ts = fg.parse_time(tw)
                        if ts is not None and t <= ts < u and str(tw.get("id", "")).isdigit():
                            ref[tw["id"]] = ts
                    calls += 1
                t = u
        hit = [i for i in ref if i in have]
        missing = sorted((ts, i) for i, ts in ref.items() if i not in have)
        total_ref += len(ref)
        total_hit += len(hit)
        hours = ", ".join(f"{a:%H:%M}-{b:%H:%M}" for a, b in sample)
        rate = f"{len(hit) / len(ref):.3f}" if ref else "n/a"
        print(f"{date}: sampled {hours}; reference {len(ref)} tweets ({calls} calls); in data {len(hit)}; recall {rate}")
        for ts, i in missing[:10]:
            print(f"    missing {i} at {ts:%H:%M:%S}")
    if total_ref:
        print(f"\nOVERALL recall {total_hit}/{total_ref} = {total_hit / total_ref:.3f}")


if __name__ == "__main__":
    fire.Fire({"run": run})
