"""
Build the V2 Twitter input for the labelling pipeline (ai-attitudes-social-media).

Per date:
  1. V1 tweets: parquet_data/tweets_{date}.parquet (already on-date only, from convert_to_parquet).
  2. Supplementary tweets: supplement_v2/tweet_data + supplement_v2/gapfill jsonl, converted
     with convert_to_parquet.extract_tweet_data, kept only if on-date and at/after the V1
     window start (pre-window tweets from the walk past the window are cut here).
  3. Union, deduped by tweet id (V1 copy wins).
  4. V2 drop rule: a tweet is dropped only if every keyword it matches locally is a
     dropped word for the way it was collected (V1: genAI, Gemini; supplement: also NVDA,
     see DROPPED_FOR_SOURCE). Tweets with no local keyword match are kept: Twitter
     matched them on something not in `text` (quoted tweet, link, ...), same as in V1.
Output: parquet_data_v2/tweets_{date}.parquet with the V1 columns plus `source`
(v1 / supplement) and `v2_keywords`; merge_report.json with per-date counts.

    python merge_v2.py run                 # all dates
    python merge_v2.py run --dates 2024-06-10
    python merge_v2.py locations           # new authors' location strings vs the US classification
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import fire
import pandas as pd

import ai_keywords as k

BASE = Path("/mnt/disk-ccc-covid3-llm/twitterapi-io")
V1_DIR = BASE / "parquet_data"
SUPP = BASE / "supplement_v2"
OUT_DIR = BASE / "parquet_data_v2"
LOCATION_DIR = BASE / "user_location_filter"
CREATED_AT_FORMAT = "%a %b %d %H:%M:%S +0000 %Y"

# Words that cannot keep a tweet on their own, by why the tweet was collected:
# - V1 tweets were collected by V1 keywords, so only the V1 words dropped in V2 (genAI,
#   Gemini) can be a V1 tweet's sole reason. NVDA was never a V1 search term: a V1 tweet
#   that shows NVDA locally was matched by a V1 keyword we cannot see, and is kept.
# - Supplementary tweets were collected by the supplementary query, which included NVDA
#   for its first ~60 calls, so NVDA-only supplementary tweets are dropped.
DROPPED_FOR_SOURCE = {
    "v1": list(k.DROPPED_V2),
    "supplement": list(k.DROPPED_V2) + list(k.NOT_ADDED_V2),
}
LOCAL_DROPPED = DROPPED_FOR_SOURCE["supplement"]


def _rx(words: Iterable[str]) -> re.Pattern:
    parts = [r"\s+".join(re.escape(p) for p in w.split()) for w in words]
    return re.compile(r"(?<![A-Za-z0-9])(" + "|".join(parts) + r")(?![A-Za-z0-9])", re.I)


V2_RX = _rx(k.KEYWORDS_V2)
DROPPED_RX = _rx(LOCAL_DROPPED)
_CANON = {w.lower(): w for w in list(k.KEYWORDS_V2) + LOCAL_DROPPED}


def matches(rx: re.Pattern, text: str) -> List[str]:
    found = {_CANON.get(re.sub(r"\s+", " ", m.group(1).lower()), m.group(1)) for m in rx.finditer(text or "")}
    return sorted(found)


def merge_day(v1: pd.DataFrame, supp: pd.DataFrame, date: str, window_start: datetime) -> Dict:
    """Pure merge of one date. Returns {'df': merged frame, 'counts': {...}}."""
    counts = {"v1_rows": len(v1), "supp_rows_raw": len(supp)}

    def parse(s):
        try:
            return datetime.strptime(s, CREATED_AT_FORMAT)
        except (TypeError, ValueError):
            return None

    supp = supp.drop_duplicates(subset=["id"])
    counts["supp_rows_unique"] = len(supp)
    ts = [parse(s) for s in supp["createdAt"]]
    on_date = pd.Series([t is not None and t.strftime("%Y-%m-%d") == date for t in ts], index=supp.index, dtype=bool)
    in_window = on_date & pd.Series([t is not None and t >= window_start for t in ts], index=supp.index, dtype=bool)
    counts["supp_off_date"] = int((~on_date).sum())
    counts["supp_before_window"] = int((on_date & ~in_window).sum())
    supp = supp[in_window]

    v1 = v1.assign(source="v1")
    supp = supp.assign(source="supplement")
    overlap = supp["id"].isin(set(v1["id"]))
    counts["supp_already_in_v1"] = int(overlap.sum())
    merged = pd.concat([v1, supp[~overlap]], ignore_index=True)
    counts["union_rows"] = len(merged)

    texts = ["" if pd.isna(s) else str(s) for s in merged["text"]]
    v2_kw = [matches(V2_RX, s) for s in texts]
    dropped_kw = [matches(DROPPED_RX, s) for s in texts]
    source = merged["source"].tolist()
    dropped_kw = [[w for w in d if w in DROPPED_FOR_SOURCE[src]] for d, src in zip(dropped_kw, source)]
    drop = pd.Series([not v and bool(d) for v, d in zip(v2_kw, dropped_kw)], index=merged.index, dtype=bool)
    counts["dropped_only_dropped_words"] = int(drop.sum())
    counts["dropped_by_word"] = {
        w: sum(1 for x, d in zip(drop, dropped_kw) if x and w in d) for w in LOCAL_DROPPED
    }
    counts["dropped_by_source"] = {
        s: sum(1 for x, src in zip(drop, source) if x and src == s) for s in ("v1", "supplement")
    }
    counts["kept_no_local_keyword"] = sum(1 for v, x in zip(v2_kw, drop) if not v and not x)
    merged = merged.assign(v2_keywords=["|".join(v) for v in v2_kw])[~drop].reset_index(drop=True)
    counts["final_rows"] = len(merged)
    counts["final_by_source"] = {k_: int(v) for k_, v in merged["source"].value_counts().items()}
    return {"df": merged, "counts": counts}


def read_supplement(date: str) -> pd.DataFrame:
    from convert_to_parquet import extract_tweet_data

    rows = []
    for path in (SUPP / "tweet_data" / f"tweets_{date}.jsonl", SUPP / "gapfill" / f"tweets_{date}.jsonl"):
        if path.exists():
            with open(path) as f:
                rows += [extract_tweet_data(json.loads(line)) for line in f]
    return pd.DataFrame(rows)


def run(dates: Optional[str] = None, out_dir: str = str(OUT_DIR)):
    since = json.load(open(SUPP / "since_times.json"))
    if dates is None:
        date_list = sorted(since)
    elif isinstance(dates, (list, tuple)):
        date_list = [str(d) for d in dates]
    else:
        date_list = [d.strip() for d in str(dates).split(",") if d.strip()]
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    report_path = out / "merge_report.json"
    report = json.load(open(report_path)) if report_path.exists() else {}
    for date in date_list:
        v1 = pd.read_parquet(V1_DIR / f"tweets_{date}.parquet", engine="fastparquet")
        supp = read_supplement(date)
        if supp.empty:
            supp = v1.iloc[0:0]
        r = merge_day(v1, supp, date, datetime.strptime(since[date], "%Y-%m-%d_%H:%M:%S_UTC"))
        tmp = out / f"tweets_{date}.parquet.tmp"
        r["df"].to_parquet(tmp, engine="fastparquet", compression="snappy", index=False)
        tmp.replace(out / f"tweets_{date}.parquet")
        report[date] = r["counts"]
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        c = r["counts"]
        print(f"{date}: V1 {c['v1_rows']} + supplement {c['final_by_source'].get('supplement', 0)} "
              f"- dropped {c['dropped_only_dropped_words']} = {c['final_rows']}")
    tot = {key: sum(report[d][key] for d in report) for key in ("v1_rows", "union_rows", "dropped_only_dropped_words", "final_rows")}
    print(f"\nALL {len(report)} dates: {tot}")


def locations(out_dir: str = str(OUT_DIR)):
    """How many supplement authors are already classified, US, or have unseen location strings."""
    analysis = json.load(open(LOCATION_DIR / "us_user_analysis.json"))
    classified = {loc for key in ("us", "non_us", "not_sure", "undecided") for loc in analysis.get(key, [])}
    us_locs = set(analysis.get("us", []))
    us_ids = set(json.load(open(LOCATION_DIR / "us_userids.json")))
    authors = {}
    for p in sorted(Path(out_dir).glob("tweets_*.parquet")):
        df = pd.read_parquet(p, columns=["author.id", "author.location", "source"], engine="fastparquet")
        df = df[df["source"] == "supplement"]
        for uid, loc in zip(df["author.id"], df["author.location"]):
            authors[str(uid)] = (loc or "").strip()
    new = {u: loc for u, loc in authors.items() if u not in us_ids}
    unseen = {loc for loc in new.values() if loc and loc not in classified}
    print(f"supplement authors: {len(authors)}; already in us_userids: {len(authors) - len(new)}")
    print(f"  not yet in list: {len(new)}; of these empty location: {sum(1 for l in new.values() if not l)}; "
          f"location classified US: {sum(1 for l in new.values() if l in us_locs)}; "
          f"classified non-US/unsure: {sum(1 for l in new.values() if l and l in classified and l not in us_locs)}; "
          f"unseen location string: {sum(1 for l in new.values() if l and l not in classified)} "
          f"({len(unseen)} distinct strings)")
    with open(Path(out_dir) / "unseen_locations.json", "w") as f:
        json.dump(sorted(unseen), f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    fire.Fire({"run": run, "locations": locations})
