"""
Clean the V2 Twitter data (parquet_data_v2, output of merge_v2.py): US authors, bot rule.
Mirrors youth-analysis/ai_weibo_clean_v2.py so the two platforms are cleaned the same way.

Rules, in order (every tweet is flagged; main sample = all rules pass):
  1. ID dedup: merge_v2 already dedups V1 + supplement by tweet id within each date; a tweet
     can only be on its own date, and the cross-date check here records that (expected 0).
  1b. Keyword in text: drop tweets whose text matches no V2 keyword (v2_keywords empty). The
     search API also matches usernames, display names and link/card text, so these are mostly
     off-topic (checked 2026-12-08: 34% keyword in username, samples about iPhones, sports).
     V1 kept and labelled them; Weibo posts always carry the keyword in the text.
  2. US authors (as V1): an author is US if any of their tweets carries a location string
     classified US (rules + gpt-5-mini, bot-detection/non_us_user_analysis.py + llm_analysis.py).
     V2 list = V1 us_userids.json + authors in the V2 data whose location string is US under
     us_user_analysis_v2.json (V1 strings + the strings classified by location_v2.py).
     Location strings are stripped before matching. V1 did not: user_location_filter.py export
     strips the strings it classifies, but generate_us_userids matched the raw string, so an
     author whose location was "USA " or "NYC " (surrounding spaces) was never US.
     Dropped tweets are counted by why: empty location / non-US / not sure / never classified.
  3. Bot filter (user decision 2026-12-09): main = drop tweets the Adroit random forest scores
     as bot (bot_model_v2.py -> bot_predictions.parquet; original model, listed_count = 0).
     Robustness: main_rule50 = instead drop every tweet of an author-date with >= 50 AI tweets
     (Howard & Kollanyi 2016; the rule Weibo uses, as Weibo has no such classifier), counted
     over the author's tweets that day that pass 1 and 1b; main_rf_nolisted = the model
     retrained without listed_count; main_no_bot_filter.

Output (BASE/parquet_clean_v2/):
  main/tweets_{date}.parquet   main sample, same columns as parquet_data_v2 (labelling input)
  flags.parquet                id, date, author.id, location_class, author_day_posts
  report/steps_per_date.csv    V1 rows, supplement added, dropped by the V2 drop rule, merged,
                               dropped by location class, dropped by bot rule, main
  report/variants_per_date.csv tweets per date under each robustness variant
  report/per_keyword.csv       per keyword: tweets matching, tweets matching only it (all / main)
  report/summary.json          totals, parameters, which US list was used, code version

    python clean_v2.py us_list --result ~/location_v2_result.json   # build the V2 US lists
    python clean_v2.py run                                          # clean + reports
"""

import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Dict, Set

import fire
import pandas as pd

import ai_keywords as k
from merge_v2 import BASE, LOCATION_DIR, OUT_DIR as MERGED_DIR

CLEAN_DIR = BASE / "parquet_clean_v2"
BOT_THRESHOLD = 50
RF_VARIANTS = ("rf", "rf_nolisted")
NO_KW = "(no keyword in text)"
LOCATION_CLASSES = ("us", "empty", "non_us", "not_sure", "unclassified")


def location_class(us_author: pd.Series, location: pd.Series, analysis: Dict[str, Set[str]]) -> pd.Series:
    """us if the author is on the US list; otherwise why not, from the tweet's location string."""
    loc = location.fillna("").astype(str).str.strip()
    out = pd.Series("unclassified", index=loc.index, dtype=object)
    out[loc.isin(analysis["not_sure"])] = "not_sure"
    out[loc.isin(analysis["non_us"])] = "non_us"
    out[loc.eq("")] = "empty"
    out[us_author.values] = "us"
    return out


def build_flags(df: pd.DataFrame, us_ids: Set[str], analysis: Dict[str, Set[str]],
                bots: pd.DataFrame = None) -> pd.DataFrame:
    """Pure: df has id, date, author.id, author.location, v2_keywords; bots (optional) has id + {rf}_bot,
    is_automated. Returns flags in the same order; tweets without a prediction are not bots."""
    f = pd.DataFrame({"id": df["id"].astype(str), "date": df["date"].values,
                      "author.id": df["author.id"].astype(str)}, index=df.index)
    f["dup_id"] = f["id"].duplicated()
    f["has_keyword"] = df["v2_keywords"].fillna("").astype(str).str.strip().ne("").values
    live = ~f["dup_id"] & f["has_keyword"]
    f["location_class"] = location_class(f["author.id"].isin(us_ids), df["author.location"], analysis)
    key = f["date"].astype(str) + "|" + f["author.id"]
    f["author_day_posts"] = key.map(key[live].value_counts()).fillna(0).astype(int)
    b = (bots.assign(id=bots["id"].astype(str)).drop_duplicates("id").set_index("id")
         if bots is not None else pd.DataFrame())
    f["rf_scored"] = f["id"].map(b["rf_prob"].notna()).fillna(False).astype(bool) if len(b) else False
    for col in [f"{v}_bot" for v in RF_VARIANTS] + ["is_automated"]:
        f[col] = f["id"].map(b[col]).fillna(False).astype(bool) if len(b) else False
    return f


def masks(f: pd.DataFrame) -> dict:
    base = ~f["dup_id"] & f["has_keyword"]
    us = f["location_class"].eq("us")
    return {
        "main": base & us & ~f["rf_bot"],
        "main_rule50": base & us & f["author_day_posts"].lt(BOT_THRESHOLD),
        "main_rf_nolisted": base & us & ~f["rf_nolisted_bot"],
        "main_no_bot_filter": base & us,
        "all_v2_with_keyword": base,
        "all_v2": ~f["dup_id"],
    }


def steps(f: pd.DataFrame, merge_report: dict = None) -> pd.DataFrame:
    g = f["date"]
    dedup = ~f["dup_id"]
    base = dedup & f["has_keyword"]
    out = pd.DataFrame(index=sorted(g.unique()))
    if merge_report is not None:
        out["v1_rows"] = pd.Series({d: merge_report[d]["v1_rows"] for d in out.index})
        out["supplement_added"] = pd.Series({d: merge_report[d]["final_by_source"].get("supplement", 0) for d in out.index})
        out["dropped_only_dropped_words"] = pd.Series({d: merge_report[d]["dropped_only_dropped_words"] for d in out.index})
    out["merged"] = g.value_counts()
    out["after_cross_date_id_dedup"] = dedup.groupby(g).sum()
    out["dropped_no_keyword_in_text"] = (dedup & ~f["has_keyword"]).groupby(g).sum()
    out["after_keyword_in_text"] = base.groupby(g).sum()
    for c in LOCATION_CLASSES[1:]:
        out[f"dropped_location_{c}"] = (base & f["location_class"].eq(c)).groupby(g).sum()
    us = base & f["location_class"].eq("us")
    out["after_us_filter"] = us.groupby(g).sum()
    out["dropped_bot"] = (us & f["rf_bot"]).groupby(g).sum()
    out["after_bot_filter_main"] = (us & ~f["rf_bot"]).groupby(g).sum()
    out = out.fillna(0).astype(int)
    out.loc["TOTAL"] = out.sum()
    return out


_CANON = {w.lower(): w for w in k.KEYWORDS_V2}


def canonical(word: str) -> str:
    """merge_v2 labels a match by its keyword, but re.I also matches Turkish dotless/dotted i
    ("Aİ", "agı"), whose lowercase is not the keyword's: fold those back onto the keyword."""
    return _CANON.get(word.replace("İ", "i").replace("ı", "i").lower(), word)


def keyword_counts(kw_col: pd.Series, keep: dict) -> pd.DataFrame:
    rows = {kw: Counter() for kw in list(k.KEYWORDS_V2) + [NO_KW]}
    for name, m in keep.items():
        for kws in kw_col[m].fillna(""):
            words = sorted({canonical(w) for w in str(kws).split("|") if w}) or [NO_KW]
            for w in words:
                rows.setdefault(w, Counter())[f"{name}_matching"] += 1
            if len(words) == 1:
                rows.setdefault(words[0], Counter())[f"{name}_only_this_keyword"] += 1
    cols = [f"{n}_{s}" for n in keep for s in ("matching", "only_this_keyword")]
    out = pd.DataFrame([[rows[w].get(c, 0) for c in cols] for w in rows], index=list(rows), columns=cols)
    out.insert(0, "in_v1", [w in k.KEYWORDS_V1 for w in out.index])
    return out.astype({c: int for c in cols}).rename_axis("keyword").reset_index()


def load_analysis(path: Path) -> Dict[str, Set[str]]:
    a = json.load(open(path))
    return {key: set(a.get(key, [])) for key in ("us", "non_us", "not_sure", "undecided")}


def us_list(result: str, merged_dir: str = str(MERGED_DIR)):
    """V2 US lists from location_v2.py's result.json. V1 files are left untouched."""
    v1 = json.load(open(LOCATION_DIR / "us_user_analysis.json"))
    new = json.load(open(result))
    v2 = {key: sorted(set(v1.get(key, [])) | set(new.get(key, []))) for key in ("us", "non_us", "not_sure")}
    v2["undecided"] = sorted(set(v1.get("undecided", [])) - set(new["us"]) - set(new["non_us"]))
    us_locs = set(v2["us"])
    ids = set(json.load(open(LOCATION_DIR / "us_userids.json")))
    n_v1 = len(ids)
    for p in sorted(Path(merged_dir).glob("tweets_*.parquet")):
        df = pd.read_parquet(p, columns=["author.id", "author.location"], engine="fastparquet")
        ids.update(df.loc[df["author.location"].fillna("").astype(str).str.strip().isin(us_locs), "author.id"].astype(str))
    json.dump(v2, open(LOCATION_DIR / "us_user_analysis_v2.json", "w"), ensure_ascii=False)
    json.dump(sorted(ids), open(LOCATION_DIR / "us_userids_v2.json", "w"))
    print(f"US location strings: V1 {len(v1['us'])} -> V2 {len(us_locs)}; US authors: V1 {n_v1} -> V2 {len(ids)}")


def git_version():
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "clean_v2.py", "merge_v2.py", "ai_keywords.py"],
                                    cwd=here, capture_output=True, text=True).stdout.strip())
        return {"git_sha": sha, "dirty": dirty}
    except OSError:
        return {"git_sha": None, "dirty": None}


def run(merged_dir: str = str(MERGED_DIR), out_dir: str = str(CLEAN_DIR), allow_v1_us_list: bool = False):
    v2_ids, v2_analysis = LOCATION_DIR / "us_userids_v2.json", LOCATION_DIR / "us_user_analysis_v2.json"
    if v2_ids.exists() and v2_analysis.exists():
        ids_path, analysis_path = v2_ids, v2_analysis
    elif allow_v1_us_list:
        ids_path, analysis_path = LOCATION_DIR / "us_userids.json", LOCATION_DIR / "us_user_analysis.json"
        print("WARNING: V2 US list missing, using the V1 list (preliminary; new authors' strings unclassified)")
    else:
        raise FileNotFoundError("us_userids_v2.json missing: run `clean_v2.py us_list` first, or pass --allow_v1_us_list")
    us_ids = set(json.load(open(ids_path)))
    analysis = load_analysis(analysis_path)

    merged = Path(merged_dir)
    files = sorted(merged.glob("tweets_*.parquet"))
    df = pd.concat([pd.read_parquet(p, engine="fastparquet").assign(date=p.stem.replace("tweets_", "")) for p in files],
                   ignore_index=True)
    print(f"{len(files)} dates, {len(df)} tweets")
    bots_path = Path(out_dir) / "bot_predictions.parquet"
    bots = pd.read_parquet(bots_path, engine="fastparquet") if bots_path.exists() else None
    if bots is None:
        raise FileNotFoundError(f"{bots_path} missing: the main bot filter needs the random-forest predictions")
    f = build_flags(df, us_ids, analysis, bots)
    us = f["location_class"].eq("us")
    keep = masks(f)

    out = Path(out_dir)
    (out / "main").mkdir(parents=True, exist_ok=True)
    (out / "report").mkdir(exist_ok=True)
    for date, part in df[keep["main"]].groupby("date"):
        tmp = out / "main" / f"tweets_{date}.parquet.tmp"
        part.drop(columns=["date"]).to_parquet(tmp, engine="fastparquet", compression="snappy", index=False)
        tmp.replace(out / "main" / f"tweets_{date}.parquet")
    f.drop(columns=["dup_id"]).to_parquet(out / "flags.parquet", engine="fastparquet", index=False)

    st = steps(f, json.load(open(merged / "merge_report.json")))
    st.to_csv(out / "report" / "steps_per_date.csv", index_label="date")
    var = pd.DataFrame({name: m.groupby(f["date"]).sum() for name, m in keep.items()})
    var.loc["TOTAL"] = var.sum()
    var.astype(int).to_csv(out / "report" / "variants_per_date.csv", index_label="date")
    keyword_counts(df["v2_keywords"], {"all_v2": keep["all_v2"], "main": keep["main"]}).to_csv(
        out / "report" / "per_keyword.csv", index=False)

    live = ~f["dup_id"] & f["has_keyword"]
    summary = {
        "params": {"bot_threshold_ge": BOT_THRESHOLD, "bot_main": "Adroit random forest, prob >= 0.5", "bot_robustness": "rule >= 50 AI tweets per author-day",
                   "location_strings_stripped_before_matching": True},
        "us_list": str(ids_path),
        "us_list_is_v1_preliminary": ids_path.name == "us_userids.json",
        "dates": len(files),
        "steps_total": {c: int(v) for c, v in st.loc["TOTAL"].items()},
        "variants_total": {name: int(m.sum()) for name, m in keep.items()},
        "authors_main": int(f.loc[keep["main"], "author.id"].nunique()),
        "author_days_at_or_over_threshold": {
            str(t): int(f.loc[live & f["author_day_posts"].ge(t), ["date", "author.id"]].drop_duplicates().shape[0])
            for t in (BOT_THRESHOLD,)
        },
        "author_days_at_or_over_threshold_us": {
            str(t): int(f.loc[live & f["location_class"].eq("us") & f["author_day_posts"].ge(t), ["date", "author.id"]]
                        .drop_duplicates().shape[0])
            for t in (BOT_THRESHOLD,)
        },
        "bot_model": {
            "predictions_file": str(bots_path) if bots is not None else None,
            "us_tweets": int((live & us).sum()),
            "us_tweets_scored": int((live & us & f["rf_scored"]).sum()),
            **{f"us_tweets_{v}_bot": int((live & us & f[f"{v}_bot"]).sum()) for v in RF_VARIANTS},
            "us_tweets_rule50_bot": int((live & us & f["author_day_posts"].ge(BOT_THRESHOLD)).sum()),
            "us_tweets_rule50_and_rf_bot": int((live & us & f["rf_bot"] & f["author_day_posts"].ge(BOT_THRESHOLD)).sum()),
            "us_tweets_x_is_automated": int((live & us & f["is_automated"]).sum()),
            "us_authors_rf_bot": int(f.loc[live & us & f["rf_bot"], "author.id"].nunique()),
            "us_authors": int(f.loc[live & us, "author.id"].nunique()),
        },
        "max_author_day_posts": int(f.loc[live, "author_day_posts"].max()),
        **git_version(),
    }
    json.dump(summary, open(out / "report" / "summary.json", "w"), indent=2)
    print(st.loc["TOTAL"].to_string())
    print(json.dumps({key: summary[key] for key in ("variants_total", "author_days_at_or_over_threshold_us", "bot_model",
                                                    "max_author_day_posts", "us_list_is_v1_preliminary")}, indent=2))


if __name__ == "__main__":
    fire.Fire({"run": run, "us_list": us_list})
