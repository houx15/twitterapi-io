import pandas as pd

import clean_v2 as c

ANALYSIS = {"us": {"Austin, TX"}, "non_us": {"London"}, "not_sure": {"the moon"}, "undecided": set()}


def tw(i, author, loc="Austin, TX", date="2024-06-10", kws="AI"):
    return {"id": str(i), "author.id": str(author), "author.location": loc, "date": date, "v2_keywords": kws}


def run(rows, us_ids=("us1", "us2", "bot", "ok")):
    df = pd.DataFrame(rows)
    f = c.build_flags(df, set(us_ids), ANALYSIS)
    return df, f, c.masks(f)


def kept(df, m):
    return set(df.loc[m, "id"])


def test_same_bot_rule_as_weibo():
    assert c.BOT_THRESHOLD == 50 and c.BOT_VARIANTS == (20, 10)


def test_us_is_by_author_id_and_drops_are_classified():
    # us2 has a London string on this tweet but is a US author (another tweet was US) -> kept, as in V1
    df, f, m = run([tw(1, "us1"), tw(2, "us2", loc="London"), tw(3, "x", loc=""), tw(4, "y", loc=None),
                    tw(5, "z", loc="London"), tw(6, "w", loc="the moon"), tw(7, "v", loc="Narnia")])
    assert kept(df, m["main"]) == {"1", "2"}
    assert list(f["location_class"]) == ["us", "us", "empty", "empty", "non_us", "not_sure", "unclassified"]


def test_cross_date_id_dedup():
    df, f, m = run([tw(1, "us1"), tw(1, "us1", date="2024-06-20")])
    assert m["all_v2"].sum() == 1


def test_bot_rule_at_or_above_50_whole_author_day():
    rows = ([tw(1000 + i, "bot") for i in range(50)] + [tw(2000 + i, "ok") for i in range(49)]
            + [tw(3000, "bot", date="2024-06-20")])
    df, f, m = run(rows)
    k = kept(df, m["main"])
    assert not k & {str(1000 + i) for i in range(50)}
    assert {str(2000 + i) for i in range(49)} <= k and "3000" in k
    assert not kept(df, m["main_bot20"]) & {str(2000 + i) for i in range(49)}
    assert m["main_no_bot_filter"].sum() == 100


def test_bot_volume_counts_all_tweets_of_the_author_day():
    # 30 tweets, only 5 show a US string, but the author is US -> all 30 count; >= 20 -> bot at 20
    rows = [tw(i, "us1", loc="Austin, TX" if i < 5 else "London") for i in range(30)]
    df, f, m = run(rows)
    assert m["main"].sum() == 30 and m["main_bot20"].sum() == 0


def test_steps_add_up():
    rows = ([tw(1, "us1"), tw(2, "x", loc=""), tw(3, "z", loc="London"), tw(4, "w", loc="the moon"),
             tw(5, "v", loc="Narnia")] + [tw(100 + i, "bot") for i in range(50)])
    df, f, m = run(rows)
    rep = {"2024-06-10": {"v1_rows": 60, "final_by_source": {"supplement": 2}, "dropped_only_dropped_words": 7}}
    t = c.steps(f, rep).loc["TOTAL"]
    assert (t["v1_rows"], t["supplement_added"], t["dropped_only_dropped_words"]) == (60, 2, 7)
    assert t["merged"] == t["after_cross_date_id_dedup"] == 55
    assert (t["dropped_location_empty"], t["dropped_location_non_us"], t["dropped_location_not_sure"],
            t["dropped_location_unclassified"]) == (1, 1, 1, 1)
    assert t["after_us_filter"] == 51 and t["dropped_bot"] == 50
    assert t["after_bot_filter_main"] == m["main"].sum() == 1


def test_keyword_counts_include_no_keyword_row_and_zero_keywords():
    df = pd.DataFrame([tw(1, "us1", kws="AI|ChatGPT"), tw(2, "us1", kws="ChatGPT"), tw(3, "z", loc="London", kws=""),
                       tw(4, "us1", kws=None)])
    f = c.build_flags(df, {"us1"}, ANALYSIS)
    m = c.masks(f)
    kc = c.keyword_counts(df["v2_keywords"], {"all_v2": m["all_v2"], "main": m["main"]}).set_index("keyword")
    assert kc.loc["ChatGPT", "all_v2_matching"] == 2 and kc.loc["ChatGPT", "all_v2_only_this_keyword"] == 1
    assert kc.loc[c.NO_KW, "all_v2_matching"] == 2 and kc.loc[c.NO_KW, "main_matching"] == 1
    assert set(c.k.KEYWORDS_V2) <= set(kc.index) and "genAI" in kc.index and "Gemini" not in kc.index


def test_location_strings_are_stripped_before_matching():
    # V1 bug: lists hold stripped strings, matching used the raw one -> "Austin, TX " was never US
    df, f, m = run([tw(1, "x", loc="  Austin, TX "), tw(2, "y", loc="London "), tw(3, "z", loc=" the moon"),
                    tw(4, "w", loc="   ")], us_ids=())
    assert list(f["location_class"]) == ["unclassified", "non_us", "not_sure", "empty"]


def test_us_list_matches_stripped_author_location(tmp_path, monkeypatch):
    import json
    loc_dir, merged = tmp_path / "loc", tmp_path / "merged"
    loc_dir.mkdir(); merged.mkdir()
    json.dump({"us": ["Austin, TX"], "non_us": [], "not_sure": [], "undecided": []}, open(loc_dir / "us_user_analysis.json", "w"))
    json.dump(["old"], open(loc_dir / "us_userids.json", "w"))
    json.dump({"us": [], "non_us": [], "not_sure": []}, open(tmp_path / "result.json", "w"))
    pd.DataFrame({"author.id": ["a", "b", "c"], "author.location": ["Austin, TX ", " London", None]}).to_parquet(
        merged / "tweets_2024-06-10.parquet", engine="fastparquet", index=False)
    monkeypatch.setattr(c, "LOCATION_DIR", loc_dir)
    c.us_list(str(tmp_path / "result.json"), str(merged))
    assert json.load(open(loc_dir / "us_userids_v2.json")) == ["a", "old"]
