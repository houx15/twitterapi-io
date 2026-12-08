"""
Reporting counts for the V2 Twitter data (parquet_data_v2, output of merge_v2.py).

Writes to parquet_data_v2/report/:
  per_date.csv     date, V1 rows, supplement added, dropped by the V2 drop rule, final rows
                   (deduped by tweet id), unique authors, exact-duplicate texts, authors already
                   in the US list
  per_keyword.csv  keyword, tweets matching it locally, tweets where it is the only match,
                   plus the same restricted to authors already in the US list
  summary.json     totals, cross-date id duplicates

Keyword counts come from the local match on `text` (column v2_keywords). A tweet can match
several keywords, so per-keyword counts sum to more than the tweet total. Tweets that Twitter
matched on something not in `text` (quoted tweet, link) have no local keyword and are counted
in the row "(no keyword in text)".

The US columns use the current us_userids.json only; authors with location strings never
classified before are not in it yet, so these are a lower bound until the location step runs.

    python report_counts.py
"""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

import ai_keywords as k
from merge_v2 import LOCATION_DIR, OUT_DIR

NO_KW = "(no keyword in text)"


def main(data_dir: str = str(OUT_DIR)):
    data = Path(data_dir)
    out = data / "report"
    out.mkdir(exist_ok=True)
    merge_report = json.load(open(data / "merge_report.json"))
    us_ids = set(json.load(open(LOCATION_DIR / "us_userids.json")))

    rows, kw_all, kw_sole, kw_all_us, kw_sole_us = [], Counter(), Counter(), Counter(), Counter()
    seen_ids, cross_date_dups = set(), 0
    for p in sorted(data.glob("tweets_*.parquet")):
        date = p.stem.replace("tweets_", "")
        df = pd.read_parquet(p, columns=["id", "text", "author.id", "source", "v2_keywords"], engine="fastparquet")
        ids = df["id"].astype(str)
        cross_date_dups += int(ids.isin(seen_ids).sum())
        seen_ids.update(ids)
        is_us = df["author.id"].astype(str).isin(us_ids)
        c = merge_report[date]
        rows.append({
            "date": date,
            "v1_rows": c["v1_rows"],
            "supplement_added": c["final_by_source"].get("supplement", 0),
            "dropped_only_dropped_words": c["dropped_only_dropped_words"],
            **{f"dropped_{w}": c["dropped_by_word"].get(w, 0) for w in ("Gemini", "NVDA")},
            "final_tweets": len(df),
            "unique_authors": df["author.id"].nunique(),
            "exact_duplicate_texts": int(df["text"].fillna("").str.strip().duplicated().sum()),
            "tweets_by_us_listed_authors": int(is_us.sum()),
        })
        for kws, us in zip(df["v2_keywords"].fillna(""), is_us):
            words = kws.split("|") if kws else [NO_KW]
            for w in words:
                kw_all[w] += 1
                kw_all_us[w] += us
            if len(words) == 1:
                kw_sole[words[0]] += 1
                kw_sole_us[words[0]] += us

    per_date = pd.DataFrame(rows)
    per_date.to_csv(out / "per_date.csv", index=False)
    order = list(k.KEYWORDS_V2) + [NO_KW]
    per_kw = pd.DataFrame({
        "keyword": order,
        "in_v1": [w in k.KEYWORDS_V1 for w in order],
        "tweets_matching": [kw_all[w] for w in order],
        "tweets_only_this_keyword": [kw_sole[w] for w in order],
        "us_listed_matching": [kw_all_us[w] for w in order],
        "us_listed_only_this_keyword": [kw_sole_us[w] for w in order],
    })
    per_kw.to_csv(out / "per_keyword.csv", index=False)
    summary = {
        "dates": len(per_date),
        "final_tweets": int(per_date["final_tweets"].sum()),
        "v1_rows": int(per_date["v1_rows"].sum()),
        "supplement_added": int(per_date["supplement_added"].sum()),
        "dropped_only_dropped_words": int(per_date["dropped_only_dropped_words"].sum()),
        "cross_date_id_duplicates": cross_date_dups,
        "exact_duplicate_texts_within_date": int(per_date["exact_duplicate_texts"].sum()),
        "tweets_by_us_listed_authors": int(per_date["tweets_by_us_listed_authors"].sum()),
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import fire

    fire.Fire(main)
