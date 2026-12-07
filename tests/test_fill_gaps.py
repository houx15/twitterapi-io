"""
Tests for fill_gaps.py against a fake twitterapi.io that reproduces every failure seen
in production: sparse pages that jump hours or thin results, false empty pages,
repeated stale pages, wrong-date junk tweets, and HTTP 503s. Ground truth is a known
timeline, so recall can be measured exactly.
"""

import json
import random
import re
import sys
import types
from datetime import datetime, timedelta

import pytest

import fill_gaps as fg

DATE = "2024-04-20"
WS = datetime(2024, 4, 20, 9, 52, 55)   # window start
WE = datetime(2024, 4, 21, 0, 0, 0)     # window end (midnight)
EMPTY_STRETCH = (datetime(2024, 4, 20, 20, 0), datetime(2024, 4, 20, 21, 0))  # genuinely no tweets
HOSTILE = dict(p_sparse=0.3, p_empty=0.15, p_repeat=0.1, p_junk=0.3)


def fmt(ts):
    return ts.strftime(fg.CREATED_AT_FORMAT)


def make_truth(seed=0, per_hour=25):
    """Tweets from 00:00 to midnight (pre-window included), none in EMPTY_STRETCH."""
    rng = random.Random(seed)
    tweets, t, seq = [], datetime(2024, 4, 20), 0
    while True:
        t += timedelta(seconds=rng.expovariate(per_hour / 3600))
        if t >= WE:
            break
        if EMPTY_STRETCH[0] <= t < EMPTY_STRETCH[1]:
            continue
        seq += 1
        tid = (int(t.timestamp() * 1000) << 22) + seq  # snowflake-like: id increases with time
        tweets.append({"id": str(tid), "createdAt": fmt(t), "text": "x"})
    return tweets


def in_window(tweets):
    return {t["id"] for t in tweets if fg.parse_time(t) and WS <= fg.parse_time(t) < WE}


class FakeAPI:
    def __init__(self, truth, seed=0, p_sparse=0.0, p_empty=0.0, p_repeat=0.0, p_junk=0.0, page=20):
        self.truth = sorted(truth, key=lambda t: -int(t["id"]))
        self.rng = random.Random(seed)
        self.p = (p_sparse, p_empty, p_repeat, p_junk)
        self.page = page
        self.calls = 0
        self.last = []
        self.queries = []

    def __call__(self, query):
        self.calls += 1
        self.queries.append(query)
        since = datetime.strptime(re.search(r"since:(\S+)", query).group(1), fg.QUERY_TIME_FORMAT)
        until = re.search(r"until:(\S+)", query)
        until = datetime.strptime(until.group(1), fg.QUERY_TIME_FORMAT) if until else None
        max_id = re.search(r"max_id:(\d+)", query)
        max_id = int(max_id.group(1)) if max_id else None
        match = [
            t for t in self.truth
            if fg.parse_time(t) >= since
            and (until is None or fg.parse_time(t) < until)
            and (max_id is None or int(t["id"]) <= max_id)
        ]
        p_sparse, p_empty, p_repeat, p_junk = self.p
        r = self.rng.random()
        if r < p_empty:
            out = []
        elif r < p_empty + p_repeat and self.last:
            out = list(self.last)
        elif r < p_empty + p_repeat + p_sparse and len(match) > self.page:
            step = max(2, len(match) // self.page)  # spread over the range: skips most tweets
            out = match[::step][: self.page]
        else:
            out = match[: self.page]
        if self.rng.random() < p_junk:
            out = out + [
                {"id": "5", "createdAt": "Thu Nov 27 09:51:15 +0000 2025"},
                {"id": "7", "createdAt": "Thu Oct 19 14:28:00 +0000 2023"},
                {"id": "9", "createdAt": ""},
            ]
        self.last = out
        return out


def crawl_with_holes(truth, holes):
    """Simulated crawl file: truth minus the given (start, end) stretches."""
    return [t for t in truth if not any(a <= fg.parse_time(t) < b for a, b in holes)]


def thinned(tweets, keep_every=4):
    """Simulated crawl that lost most tweets to thinned pages, with no visible long gap."""
    return [t for i, t in enumerate(tweets) if i % keep_every == 0]


def id_times(tweets):
    return {t["id"]: fg.parse_time(t) for t in tweets if fg.parse_time(t) and WS <= fg.parse_time(t) < WE}


def run_fill(api, existing, **kw):
    collected = []
    report = fg.fill_date(api, "(x)", WS, WE, id_times(existing), sink=collected.extend, **kw)
    got = in_window(list(existing) + collected)
    return report, got


HOLES = [
    (datetime(2024, 4, 20, 9, 52, 55), datetime(2024, 4, 20, 14, 18)),  # the real 2024-04-20 case
    (datetime(2024, 4, 20, 16, 0), datetime(2024, 4, 20, 17, 30)),
    (datetime(2024, 4, 20, 22, 10), datetime(2024, 4, 20, 23, 0)),
]
N_SLICES = len(fg.make_slices(WS, WE))


# ---------------------------------------------------------------- pure helpers


def test_find_holes_includes_edges_and_is_strict():
    t = lambda h, m=0: datetime(2024, 4, 20, h, m)
    holes = fg.find_holes([t(12), t(12, 20), t(13, 30)], t(11), t(14), timedelta(minutes=30))
    assert holes == [(t(11), t(12)), (t(12, 20), t(13, 30))]  # 13:30->14:00 is exactly 30, not >
    assert fg.find_holes([], t(11), t(12), timedelta(minutes=30)) == [(t(11), t(12))]


def test_slices_cover_window_exactly_at_whole_hours():
    s = fg.make_slices(WS, WE)
    assert s[0] == (WS, datetime(2024, 4, 20, 10, 0))
    assert s[-1] == (datetime(2024, 4, 20, 23, 0), WE)
    assert all(a < b for a, b in s) and all(s[i][1] == s[i + 1][0] for i in range(len(s) - 1))
    assert N_SLICES == 15


# ---------------------------------------------------------------- fill_date


def test_complete_timeline_adds_nothing_and_settles_in_quiet_passes():
    truth = make_truth()
    api = FakeAPI(truth)
    report, got = run_fill(api, truth)
    assert report["tweets_added"] == 0
    # slices with tweets settle after QUIET_PASSES; the empty 20:00-21:00 slice needs QUIET_PASSES_EMPTY
    assert report["rounds"] == fg.QUIET_PASSES_EMPTY
    assert report["quiet"][fg.qtime(datetime(2024, 4, 20, 12, 0))] == fg.QUIET_PASSES
    assert report["unsettled_slices"] == []


def test_clean_api_recovers_everything():
    truth = make_truth()
    api = FakeAPI(truth)
    report, got = run_fill(api, crawl_with_holes(truth, HOLES))
    assert got == in_window(truth)
    assert report["unsettled_slices"] == []


def test_thinned_crawl_without_long_gaps_is_recovered():
    truth = make_truth()
    existing = thinned(truth)
    assert not fg.find_holes([fg.parse_time(t) for t in existing], WS, EMPTY_STRETCH[0])  # invisible to hole detection
    api = FakeAPI(truth, seed=1, **HOSTILE)
    report, got = run_fill(api, existing)
    assert len(got & in_window(truth)) / len(in_window(truth)) >= 0.98


@pytest.mark.parametrize("seed", range(25))
def test_hostile_api_recall(seed):
    truth = make_truth(seed)
    api = FakeAPI(truth, seed=seed, **HOSTILE)
    report, got = run_fill(api, crawl_with_holes(truth, HOLES))
    want = in_window(truth)
    assert len(got & want) / len(want) >= 0.98, report
    assert got <= want, "junk or out-of-window tweets leaked in"
    assert report["unsettled_slices"] == []
    assert api.calls < 600


def test_hostile_api_mean_recall_over_many_seeds():
    recalls, calls = [], []
    for seed in range(40):
        truth = make_truth(100 + seed)
        api = FakeAPI(truth, seed=seed, **HOSTILE)
        _, got = run_fill(api, thinned(crawl_with_holes(truth, HOLES)))
        want = in_window(truth)
        recalls.append(len(got & want) / len(want))
        calls.append(api.calls)
    assert sum(recalls) / len(recalls) >= 0.995, sorted(recalls)[:5]
    print(f"mean calls per date under hostile API: {sum(calls) / len(calls):.0f}")


def test_genuinely_empty_window_settles_with_minimum_calls():
    api = FakeAPI([])
    report, got = run_fill(api, [])
    per_slice = sum(fg.SUBDIVISIONS[i % len(fg.SUBDIVISIONS)] for i in range(fg.QUIET_PASSES_EMPTY))
    assert api.calls == N_SLICES * per_slice  # one call per sub-window per pass
    assert report["unsettled_slices"] == [] and got == set()


def test_false_empty_responses_alone_cannot_settle_a_slice_with_tweets():
    truth = make_truth()
    api = FakeAPI(truth, seed=2, p_empty=0.4)  # very flaky, nothing else wrong
    report, got = run_fill(api, crawl_with_holes(truth, HOLES))
    assert len(got & in_window(truth)) / len(in_window(truth)) >= 0.97


def _unreturnable(n=40):
    """Crawl-file tweets the current query can never return (like NVDA-only tweets)."""
    return {str(10**17 + i): WS + timedelta(minutes=3 * i) for i in range(n)}


def test_unreturnable_crawl_tweets_block_settling_unless_excluded_from_expected():
    truth = make_truth()
    existing = {**id_times(crawl_with_holes(truth, HOLES)), **_unreturnable()}
    stuck = fg.fill_date(FakeAPI(truth), "(x)", WS, WE, existing, max_rounds=4)
    assert stuck["unsettled_slices"], "known tweets that never come back must block settling"
    expected = set(existing) - set(_unreturnable())
    ok = fg.fill_date(FakeAPI(truth), "(x)", WS, WE, existing, expected_ids=expected)
    assert ok["unsettled_slices"] == []


def test_a_vanished_tweet_is_tolerated_but_sparse_pages_are_not():
    truth = make_truth()
    gone = next(t for t in truth if datetime(2024, 4, 20, 15, 20) <= fg.parse_time(t))  # outside HOLES
    assert not any(a <= fg.parse_time(gone) < b for a, b in HOLES)
    api = FakeAPI([t for t in truth if t["id"] != gone["id"]])  # deleted since the crawl
    report, got = run_fill(api, crawl_with_holes(truth, HOLES))
    assert report["unsettled_slices"] == []
    assert got == in_window(truth)  # still in the data from the crawl file


def test_never_returned_crawl_tweets_stop_blocking_after_a_few_passes():
    # like the real "Se llama ..." / deleted "11.5B LLaMA" tweets: in the crawl file, have a
    # query word (so they are expected), but the API never returns them again
    truth = make_truth()
    hidden = [t for t in truth if datetime(2024, 4, 20, 19, 0) <= fg.parse_time(t) < datetime(2024, 4, 20, 19, 20)][:3]
    assert len(hidden) == 3
    api = FakeAPI([t for t in truth if t not in hidden])
    report, got = run_fill(api, truth)  # crawl already complete, including the hidden ones
    assert report["unsettled_slices"] == []
    assert {t["id"] for t in hidden} <= got  # still kept in the data


def test_resume_does_not_treat_settled_history_as_free_quiet_passes(tmp_path, monkeypatch):
    # a resumed run must not count a pass as consistent just because ever_returned is empty
    truth = make_truth()
    _setup_run_dir(tmp_path, truth)
    api = FakeAPI(truth, seed=4, **HOSTILE)
    monkeypatch.setattr(fg, "make_fetch", lambda: api)
    fg.run(dates=DATE, base=str(tmp_path))
    r = json.load(open(tmp_path / "gapfill" / f"report_{DATE}.json"))
    assert r["tweets_in_window_after"] >= 0.98 * len(in_window(truth))


def test_tweet_exactly_on_a_slice_boundary_is_recovered():
    truth = make_truth()
    edge = {"id": str((int(datetime(2024, 4, 20, 12, 0).timestamp() * 1000) << 22) + 999),
            "createdAt": fmt(datetime(2024, 4, 20, 12, 0, 0)), "text": "x"}
    truth = sorted(truth + [edge], key=lambda t: int(t["id"]))
    existing = [t for t in truth if t["id"] != edge["id"]]  # crawl missed exactly that tweet
    report, got = run_fill(FakeAPI(truth), existing)
    assert edge["id"] in got


def test_junk_only_responses_are_never_counted():
    junk = lambda q: [{"id": "5", "createdAt": "Thu Nov 27 09:51:15 +0000 2025"},
                      {"id": "7", "createdAt": "Thu Oct 19 14:28:00 +0000 2023"}]
    report, got = run_fill(junk, [])
    assert got == set() and report["tweets_added"] == 0
    assert report["unsettled_slices"] == []


def test_api_that_never_ends_is_bounded_and_reported():
    counter = {"n": 0}

    def endless(q):  # a brand-new in-window tweet on every call: never quiet
        counter["n"] += 1
        return [{"id": str(10**18 - counter["n"]), "createdAt": fmt(WS + timedelta(seconds=1))}]

    report = fg.fill_date(endless, "(x)", WS, WE, {}, max_rounds=2)
    assert report["calls"] <= 2 * N_SLICES * fg.MAX_CALLS_PER_HOLE
    assert report["unsettled_slices"], "slices that never settle must be reported"


def test_queries_are_bounded_to_slices_and_fit_the_length_limit():
    truth = make_truth()
    api = FakeAPI(truth)
    fg.fill_date(api, fg.base_query_for(DATE), WS, WE, id_times(crawl_with_holes(truth, HOLES)))
    first = api.queries[0]
    assert f"since:{fg.qtime(WS)}" in first and "until:2024-04-20_10:00:00_UTC" in first
    assert all(len(q) <= fg.MAX_QUERY_LENGTH for q in api.queries)
    assert all(" -AI " in q and "lang:en" in q for q in api.queries)


# ---------------------------------------------------------------- make_fetch / run (IO)


class _Resp:
    def __init__(self, code, payload=None):
        self.status_code, self._p, self.text = code, payload or {}, "x"

    def json(self):
        return self._p


def _fake_requests(monkeypatch, responder):
    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(
        get=responder, exceptions=types.SimpleNamespace(RequestException=Exception)))
    monkeypatch.setitem(sys.modules, "config", types.SimpleNamespace(API_KEY="k", API_URL="u"))
    monkeypatch.setattr(fg.time, "sleep", lambda s: None)


def test_make_fetch_retries_503_then_succeeds(monkeypatch):
    seq = [_Resp(503), _Resp(503), _Resp(200, {"tweets": [{"id": "1"}]})]
    _fake_requests(monkeypatch, lambda *a, **k: seq.pop(0))
    assert fg.make_fetch()("q") == [{"id": "1"}]


def test_make_fetch_raises_on_400(monkeypatch):
    _fake_requests(monkeypatch, lambda *a, **k: _Resp(400))
    with pytest.raises(RuntimeError):
        fg.make_fetch()("q")


def _setup_run_dir(tmp_path, truth):
    (tmp_path / "tweet_data").mkdir()
    with open(tmp_path / "tweet_data" / f"tweets_{DATE}.jsonl", "w") as f:
        for t in crawl_with_holes(truth, HOLES):
            f.write(json.dumps(t) + "\n")
    json.dump({DATE: fg.qtime(WS)}, open(tmp_path / "since_times.json", "w"))


def test_crash_mid_run_keeps_progress_and_rerun_resumes(tmp_path, monkeypatch):
    truth = make_truth()
    _setup_run_dir(tmp_path, truth)
    api = FakeAPI(truth)

    class Outage(Exception):
        pass

    def dies_after_40(q):
        if api.calls >= 40:
            raise Outage("API down")
        return api(q)

    monkeypatch.setattr(fg, "make_fetch", lambda: dies_after_40)
    with pytest.raises(Outage):
        fg.run(dates=DATE, base=str(tmp_path))
    partial = json.load(open(tmp_path / "gapfill" / f"report_{DATE}.json"))
    assert partial["complete"] is False and partial["calls_total"] > 0
    assert any(v > 0 for v in partial["passes"].values()), "progress must survive the crash"

    fresh = FakeAPI(truth)
    monkeypatch.setattr(fg, "make_fetch", lambda: api)
    calls_before = api.calls
    fg.run(dates=DATE, base=str(tmp_path))
    final = json.load(open(tmp_path / "gapfill" / f"report_{DATE}.json"))
    assert final["complete"] is True and final["unsettled_slices"] == []
    assert final["tweets_in_window_after"] == len(in_window(truth))
    # resuming must cost less than starting over
    fresh_dir = tmp_path / "fresh"
    fresh_dir.mkdir()
    _setup_run_dir(fresh_dir, truth)
    monkeypatch.setattr(fg, "make_fetch", lambda: fresh)
    fg.run(dates=DATE, base=str(fresh_dir))
    assert api.calls - calls_before < fresh.calls


def test_run_dry_run_then_fill_then_resume_with_no_calls(tmp_path, monkeypatch, capsys):
    truth = make_truth()
    (tmp_path / "tweet_data").mkdir()
    with open(tmp_path / "tweet_data" / f"tweets_{DATE}.jsonl", "w") as f:
        for t in crawl_with_holes(truth, HOLES):
            f.write(json.dumps(t) + "\n")
    json.dump({DATE: fg.qtime(WS)}, open(tmp_path / "since_times.json", "w"))
    api = FakeAPI(truth, seed=3, **HOSTILE)
    monkeypatch.setattr(fg, "make_fetch", lambda: api)

    fg.run(dates=DATE, dry_run=True, base=str(tmp_path))
    assert api.calls == 0 and "slices unsettled" in capsys.readouterr().out

    fg.run(dates=DATE, base=str(tmp_path))
    report = json.load(open(tmp_path / "gapfill" / f"report_{DATE}.json"))
    want = len(in_window(truth))
    assert 0.98 * want <= report["tweets_in_window_after"] <= want  # recovered, deduped by id
    assert report["tweets_in_window_before"] == len(in_window(crawl_with_holes(truth, HOLES)))
    first_calls = api.calls

    fg.run(dates=DATE, base=str(tmp_path))  # resume: every slice already settled
    assert api.calls == first_calls
