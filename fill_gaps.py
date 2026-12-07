"""
Fill holes in the supplementary V2 crawl.

Why: date_tweet_crawler pages backward with max_id = oldest tweet of the last page. When
twitterapi.io returns a sparse page (seen: one page jumping 14:18 -> 01:11), everything
in between is skipped. At V1 density (~100 tweets/min) that costs minutes; at the
supplement's ~25 tweets/hour it costs hours (2024-04-20: 107 tweets in a skipped
09:52-14:18 stretch, 5 of them in the crawl file).

How: hole detection alone is not enough, because a page that thins results ~5x leaves
gaps shorter than any sensible threshold. So the V1 window [window start, midnight) is
cut into hour slices and every slice is walked repeatedly with a query bounded to it
(since:/until:, then max_id). A slice is settled only after QUIET_PASSES consecutive
passes find no tweet id not already known (crawl file + earlier fills); one pass ends
after WALK_EMPTY_RETRIES empty responses in a row. Thinned/sparse pages differ between
passes, so the union converges, and no single response can settle a slice. Slices that
do not settle within MAX_ROUNDS are reported.

Output (append-only, resumable; dedup by id at merge time):
    {BASE}/gapfill/tweets_{date}.jsonl   every tweet returned by a fill query
    {BASE}/gapfill/report_{date}.json    per-slice quiet counts, calls, tweets added, unsettled slices

Usage (google-server):
    python fill_gaps.py run --dry_run          # list holes per date, no API calls
    python fill_gaps.py run --dates 2024-04-20,2025-03-20
    python fill_gaps.py run                    # all dates in since_times.json
"""

import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import fire

BASE = "/mnt/disk-ccc-covid3-llm/twitterapi-io/supplement_v2"
CREATED_AT_FORMAT = "%a %b %d %H:%M:%S +0000 %Y"
QUERY_TIME_FORMAT = "%Y-%m-%d_%H:%M:%S_UTC"
MIN_GAP = timedelta(minutes=30)       # only for the dry-run hole listing
EMPTY_RETRIES = 3
MAX_CALLS_PER_HOLE = 60
SLICE = timedelta(hours=1)
WALK_EMPTY_RETRIES = 2                # empty responses in a row that end one pass of a slice
QUIET_PASSES = 2                      # consistent passes in a row with nothing new that settle a slice
QUIET_PASSES_EMPTY = 3                # same, for a slice with no known tweet (consistency uncheckable)
SUBDIVISIONS = (1, 2, 3)              # pass k walks the hour as SUBDIVISIONS[k % 3] sub-windows, so
                                      # successive passes send different queries (a deterministic
                                      # sparse response to one query is not repeated by the next)
PAGE_SIZE = 20
MISSING_TOLERANCE = 0.05              # a consistent pass may miss max(1, 5%) of expected tweets
UNRETURNED_AFTER_PASSES = 3           # known tweets never returned in this many passes stop counting
MAX_ROUNDS = 20                       # simulated 45%-bad API: 10 left slices unsettled, 20 settles all
MAX_QUERY_LENGTH = 512

logger = logging.getLogger(__name__)

Tweet = Dict
Fetch = Callable[[str], List[Tweet]]


def parse_time(tweet: Tweet) -> Optional[datetime]:
    try:
        return datetime.strptime(tweet.get("createdAt") or "", CREATED_AT_FORMAT)
    except ValueError:
        return None


def qtime(dt: datetime) -> str:
    return dt.strftime(QUERY_TIME_FORMAT)


def find_holes(
    times: Iterable[datetime], start: datetime, end: datetime, min_gap: timedelta = MIN_GAP
) -> List[Tuple[datetime, datetime]]:
    """Gaps longer than min_gap between consecutive times in [start, end), edges included."""
    inside = sorted({t for t in times if start <= t < end})
    points = [start] + inside + [end]
    return [(a, b) for a, b in zip(points, points[1:]) if b - a > min_gap]


def within(hole: Tuple[datetime, datetime], intervals: Iterable[Tuple[datetime, datetime]]) -> bool:
    a, b = hole
    return any(ca <= a and b <= cb for ca, cb in intervals)


def walk_hole(
    fetch: Fetch,
    base_query: str,
    a: datetime,
    b: datetime,
    language: str = "en",
    empty_retries: int = EMPTY_RETRIES,
    max_calls: int = MAX_CALLS_PER_HOLE,
    strict_lower: bool = True,
    stop_on_short_page: bool = False,
    page_size: int = PAGE_SIZE,
) -> Dict:
    """
    Walk hole [a, b) backward. Returns the tweets found inside it, every tweet returned,
    calls made, and `confirmed_empty_below`: the time t such that [a, t) was confirmed
    empty by empty_retries consecutive responses (None if not confirmed).
    """
    found: Dict[str, Tweet] = {}
    returned: List[Tweet] = []
    max_id: Optional[int] = None
    empties = calls = 0
    while calls < max_calls:
        tail = f"max_id:{max_id}" if max_id is not None else f"until:{qtime(b)}"
        query = f"{base_query} lang:{language} since:{qtime(a)} {tail}"
        if len(query) > MAX_QUERY_LENGTH:
            raise ValueError(f"query is {len(query)} chars > {MAX_QUERY_LENGTH}")
        tweets = fetch(query)
        calls += 1
        returned.extend(tweets)
        inside = []
        for t in tweets:
            ts = parse_time(t)
            # strict_lower: when a is an existing tweet's time (hole edge), since: is
            # inclusive so that tweet comes back on every query and must not count
            if ts is None or not str(t.get("id", "")).isdigit():
                continue
            if not ((a < ts) if strict_lower else (a <= ts)) or not ts < b:
                continue
            if max_id is not None and int(t["id"]) > max_id:
                continue
            inside.append(t)
        new = [t for t in inside if t["id"] not in found]
        if not new:
            empties += 1
            if empties >= empty_retries or stop_on_short_page:
                break
            continue
        empties = 0
        for t in new:
            found[t["id"]] = t
        max_id = min(int(t["id"]) for t in found.values()) - 1
        if stop_on_short_page and len(inside) < page_size:
            break  # a short page ends this pass; later passes provide the redundancy

    confirmed_below = None
    if empties >= empty_retries:
        confirmed_below = min(parse_time(t) for t in found.values()) if found else b
    return {
        "found": found,
        "returned": returned,
        "calls": calls,
        "confirmed_empty_below": confirmed_below,
    }


def make_slices(window_start: datetime, window_end: datetime, slice_len: timedelta = SLICE) -> List[Tuple[datetime, datetime]]:
    """[window_start, window_end) cut at whole hours (first slice may be partial)."""
    slices, a = [], window_start
    while a < window_end:
        b = min((a.replace(minute=0, second=0, microsecond=0) + slice_len), window_end)
        slices.append((a, b))
        a = b
    return slices


def fill_date(
    fetch: Fetch,
    base_query: str,
    window_start: datetime,
    window_end: datetime,
    existing: Dict[str, datetime],
    sink: Optional[Callable[[List[Tweet]], None]] = None,
    expected_ids: Optional[Iterable[str]] = None,
    missing_tolerance: float = MISSING_TOLERANCE,
    checkpoint: Optional[Callable[[Dict], None]] = None,
    returned_ids: Optional[Iterable[str]] = None,
    quiet: Optional[Dict[str, int]] = None,
    passes: Optional[Dict[str, int]] = None,
    quiet_passes: int = QUIET_PASSES,
    quiet_passes_empty: int = QUIET_PASSES_EMPTY,
    max_rounds: int = MAX_ROUNDS,
    **walk_kwargs,
) -> Dict:
    """
    Repeated passes over hour slices of [window_start, window_end). Each pass walks a
    slice with a bounded query. A pass is *quiet* only if it is consistent with what we
    already know -- it returned every known tweet of the slice -- and found nothing new.
    Sparse, thinned or falsely empty responses omit known tweets, so they never count.
    A slice settles after `quiet_passes` quiet passes in a row (`quiet_passes_empty` if
    the slice has no known tweet at all, where consistency cannot be checked).
    `existing` is {tweet id: createdAt}; `quiet` carries progress across runs.

    Consistency is checked against *expected* tweets only: `expected_ids` (default: all
    existing) plus every tweet a fill query has returned. Callers pass only tweets the
    current query can return (e.g. not NVDA-only tweets crawled before NVDA was dropped).
    A pass may miss up to max(1, missing_tolerance * expected) of them, so a few tweets
    that vanish (deleted since) cannot block a slice forever, while sparse pages (miss
    about half) and false empties (miss all) still fail the check.
    """
    known: Dict[str, datetime] = dict(existing)
    expected = set(existing if expected_ids is None else expected_ids)
    ever_returned: set = set(returned_ids or ())  # ids some fill query has returned (any run)
    quiet = dict(quiet or {})
    passes = dict(passes or {})
    slices = make_slices(window_start, window_end)
    walk_kwargs.setdefault("empty_retries", WALK_EMPTY_RETRIES)
    walk_kwargs.setdefault("strict_lower", False)
    walk_kwargs.setdefault("stop_on_short_page", True)

    def sub_windows(a, b, n):
        step = (b - a) / n
        edges = [a + step * i for i in range(n)] + [b]
        return [(edges[i].replace(microsecond=0), edges[i + 1].replace(microsecond=0)) for i in range(n)]

    def needed(a, b):
        has_expected = any(a <= t < b for i, t in known.items() if i in expected)
        return quiet_passes if has_expected else quiet_passes_empty

    def is_open(s):
        return quiet.get(qtime(s[0]), 0) < needed(*s)

    calls = added = rounds = inconsistent = 0
    open_slices = [s for s in slices if is_open(s)]

    def summary(complete: bool) -> Dict:
        return {
            "complete": complete,
            "slices": len(slices),
            "rounds": rounds,
            "calls": calls,
            "tweets_added": added,
            "inconsistent_passes": inconsistent,
            "quiet": dict(quiet),
            "passes": dict(passes),
            "unsettled_slices": [(qtime(a), qtime(b)) for a, b in slices if is_open((a, b))],
        }
    while open_slices and rounds < max_rounds:
        rounds += 1
        for a, b in open_slices:
            key = qtime(a)
            expected_here = {i for i, t in known.items() if a <= t < b and i in expected}
            if passes.get(key, 0) >= UNRETURNED_AFTER_PASSES:
                # after that many passes, a known tweet no fill query has ever returned is
                # one the query cannot return (deleted, other language, ...): it stays in
                # the data but no longer decides consistency
                expected_here &= ever_returned
            n_sub = SUBDIVISIONS[passes.get(key, 0) % len(SUBDIVISIONS)]
            passes[key] = passes.get(key, 0) + 1
            found: Dict[str, Tweet] = {}
            for sa, sb in sub_windows(a, b, n_sub):
                r = walk_hole(fetch, base_query, sa, sb, **walk_kwargs)
                calls += r["calls"]
                if sink and r["returned"]:
                    sink(r["returned"])
                found.update(r["found"])
            new_ids = set(found) - set(known)
            for i in new_ids:
                known[i] = parse_time(found[i])
            added += len(new_ids)
            expected |= set(found)
            ever_returned |= set(found)
            missing = len(expected_here - set(found))
            consistent = missing <= max(1, int(missing_tolerance * len(expected_here)))
            inconsistent += not consistent
            if new_ids:
                quiet[key] = 0                       # still discovering
            elif consistent:
                quiet[key] = quiet.get(key, 0) + 1   # full, consistent pass, nothing new
            # inconsistent and nothing new: no evidence either way, count unchanged
            if checkpoint:
                checkpoint(summary(complete=False))
        open_slices = [s for s in slices if is_open(s)]
    return summary(complete=True)


# ----------------------------------------------------------------------------- IO


def read_tweet_times(paths: Iterable[Path], date: str) -> Dict[str, datetime]:
    """{tweet id: createdAt} for tweets dated `date`, deduped by id across files."""
    out: Dict[str, datetime] = {}
    for p in paths:
        if not p.exists():
            continue
        with open(p) as f:
            for line in f:
                t = json.loads(line)
                ts = parse_time(t)
                if ts is not None and t.get("id") and ts.strftime("%Y-%m-%d") == date:
                    out[str(t["id"])] = ts
    return out


def query_matchable_ids(crawl_file: Path, fill_file: Path) -> set:
    """
    Ids the current query can return: everything a fill query returned, plus crawl
    tweets whose text has a current query word and no excluded word. Excludes e.g.
    NVDA-only tweets crawled before NVDA was dropped from the query.
    """
    import re

    import ai_keywords as k

    def rx(words):
        parts = [r"\s+".join(re.escape(p) for p in w.split()) for w in words]
        return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(parts) + r")(?![A-Za-z0-9])", re.I)

    want, avoid = rx(k.QUERY_WORDS_V2), rx(k.QUERY_EXCLUDE_V2)
    ids = set()
    if fill_file.exists():
        with open(fill_file) as f:
            ids |= {str(json.loads(line).get("id")) for line in f}
    if crawl_file.exists():
        with open(crawl_file) as f:
            for line in f:
                t = json.loads(line)
                text = t.get("text") or ""
                if want.search(text) and not avoid.search(text):
                    ids.add(str(t.get("id")))
    return ids


def make_fetch(retries: int = 10, base_delay: float = 2.0, max_delay: float = 120.0) -> Fetch:
    import requests

    import config

    headers = {"X-API-Key": config.API_KEY}

    def fetch(query: str) -> List[Tweet]:
        for attempt in range(retries):
            try:
                r = requests.get(
                    config.API_URL,
                    headers=headers,
                    params={"queryType": "Latest", "query": query},
                    timeout=30,
                )
            except requests.exceptions.RequestException as e:
                logger.warning(f"request error {e}, retry {attempt + 1}/{retries}")
                time.sleep(min(max_delay, base_delay * 2 ** attempt))
                continue
            if r.status_code == 200:
                return r.json().get("tweets", []) or []
            if r.status_code == 429 or r.status_code >= 500:
                logger.warning(f"HTTP {r.status_code}, retry {attempt + 1}/{retries}")
                time.sleep(min(max_delay, base_delay * 2 ** attempt))
                continue
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        raise RuntimeError(f"gave up after {retries} retries")

    return fetch


def base_query_for(date: str) -> str:
    import types

    import ai_keywords as k
    from date_tweet_crawler import build_query

    cfg = types.SimpleNamespace(LANGUAGE="en", EXCLUDE_KEYWORDS=k.QUERY_EXCLUDE_V2)
    return build_query(k.QUERY_WORDS_V2, date, cfg).rsplit(" lang:", 1)[0]


def run(dates: Optional[str] = None, dry_run: bool = False, base: str = BASE):
    """
    Args:
        dates: comma-separated dates (default: every date in since_times.json)
        dry_run: list holes per date without any API call
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    base_path = Path(base)
    since = json.load(open(base_path / "since_times.json"))
    if dates is None:
        date_list = sorted(since)
    elif isinstance(dates, (list, tuple)):
        date_list = [str(d) for d in dates]
    else:
        date_list = [d.strip() for d in str(dates).split(",") if d.strip()]
    out_dir = base_path / "gapfill"
    out_dir.mkdir(exist_ok=True)
    fetch = None if dry_run else make_fetch()

    for date in date_list:
        window_start = datetime.strptime(since[date], QUERY_TIME_FORMAT)
        window_end = datetime.strptime(date, "%Y-%m-%d") + timedelta(days=1)
        crawl_file = base_path / "tweet_data" / f"tweets_{date}.jsonl"
        fill_file = out_dir / f"tweets_{date}.jsonl"
        report_file = out_dir / f"report_{date}.json"
        id_times = read_tweet_times([crawl_file, fill_file], date)
        in_window = {i: t for i, t in id_times.items() if window_start <= t < window_end}
        in_window_ids = set(in_window)
        expected = query_matchable_ids(crawl_file, fill_file)
        prev = json.load(open(report_file)) if report_file.exists() else {}
        quiet = prev.get("quiet", {})
        slices = make_slices(window_start, window_end)

        def needed(a, b):
            has = any(a <= t < b for i, t in in_window.items() if i in expected)
            return QUIET_PASSES if has else QUIET_PASSES_EMPTY

        open_slices = [s for s in slices if quiet.get(qtime(s[0]), 0) < needed(*s)]
        holes = find_holes(set(id_times.values()), window_start, window_end)
        hours = sum((b - a).total_seconds() for a, b in holes) / 3600
        print(
            f"{date}: {len(in_window_ids)} tweets in window, {len(open_slices)}/{len(slices)} "
            f"slices unsettled, {len(holes)} holes > {MIN_GAP} ({hours:.1f} h)"
        )
        if dry_run or not open_slices:
            continue

        def sink(tweets, path=fill_file):
            with open(path, "a") as f:
                for t in tweets:
                    f.write(json.dumps(t) + "\n")

        def save(report, final=False, path=report_file, prev=prev, before=len(in_window_ids)):
            report = dict(report)
            report["date"] = date
            report["tweets_in_window_before"] = prev.get("tweets_in_window_before", before)
            report["calls_total"] = prev.get("calls_total", 0) + report["calls"]
            if final:
                report["tweets_in_window_after"] = sum(
                    window_start <= t < window_end
                    for t in read_tweet_times([crawl_file, fill_file], date).values()
                )
            tmp = path.with_suffix(".json.tmp")
            with open(tmp, "w") as f:
                json.dump(report, f, indent=2)
            tmp.replace(path)  # atomic: a crash mid-write never leaves a broken report
            return report

        report = fill_date(
            fetch, base_query_for(date), window_start, window_end, in_window,
            sink=sink, quiet=quiet, passes=prev.get("passes", {}), expected_ids=expected,
            checkpoint=save, returned_ids=set(read_tweet_times([fill_file], date)),
        )
        report = save(report, final=True)
        print(
            f"  -> {report['calls']} calls, +{report['tweets_added']} tweets, "
            f"{len(report['unsettled_slices'])} unsettled, now {report['tweets_in_window_after']} in window"
        )


if __name__ == "__main__":
    fire.Fire({"run": run})
