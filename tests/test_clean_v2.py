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


def test_main_bot_filter_is_the_rf_and_rule50_is_the_robustness_variant():
    assert c.BOT_THRESHOLD == 50 and c.RF_VARIANTS == ("rf", "rf_nolisted")
    assert not hasattr(c, "BOT_VARIANTS")
    m = c.masks(c.build_flags(pd.DataFrame([tw(1, "us1")]), {"us1"}, ANALYSIS))
    assert set(m) == {"main", "main_rule50", "main_rf_nolisted", "main_no_bot_filter", "all_v2_with_keyword", "all_v2"}


def test_rf_variant_drops_scored_bots_only():
    rows = [tw(1, "us1"), tw(2, "us1"), tw(3, "us2"), tw(4, "us2")]
    bots = pd.DataFrame({"id": ["1", "3", "4"], "rf_prob": [0.9, 0.2, 0.6], "rf_bot": [True, False, True],
                         "rf_nolisted_bot": [True, False, False], "is_automated": [False, False, True]})
    df = pd.DataFrame(rows)
    f = c.build_flags(df, {"us1", "us2"}, ANALYSIS, bots)
    m = c.masks(f)
    assert kept(df, m["main"]) == {"2", "3"}               # RF is the main filter; tweet 2 has no prediction -> kept
    assert kept(df, m["main_rf_nolisted"]) == {"2", "3", "4"}
    assert kept(df, m["main_rule50"]) == {"1", "2", "3", "4"}
    assert list(f["rf_scored"]) == [True, False, True, True] and f["is_automated"].sum() == 1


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
    k = kept(df, m["main_rule50"])
    assert not k & {str(1000 + i) for i in range(50)}
    assert {str(2000 + i) for i in range(49)} <= k and "3000" in k
    assert m["main_no_bot_filter"].sum() == 100


def test_bot_volume_counts_all_tweets_of_the_author_day():
    # 50 tweets, only 5 show a US string, but the author is US -> all 50 count -> bot
    rows = [tw(i, "us1", loc="Austin, TX" if i < 5 else "London") for i in range(50)]
    df, f, m = run(rows)
    assert m["main_rule50"].sum() == 0 and m["main_no_bot_filter"].sum() == 50


def test_steps_add_up():
    rows = ([tw(1, "us1"), tw(2, "x", loc=""), tw(3, "z", loc="London"), tw(4, "w", loc="the moon"),
             tw(5, "v", loc="Narnia")] + [tw(100 + i, "bot") for i in range(50)])
    df = pd.DataFrame(rows)
    ids = [str(100 + i) for i in range(50)]
    bots = pd.DataFrame({"id": ids, "rf_prob": 0.9, "rf_bot": True, "rf_nolisted_bot": True, "is_automated": False})
    f = c.build_flags(df, {"us1", "us2", "bot", "ok"}, ANALYSIS, bots)
    m = c.masks(f)
    rep = {"2024-06-10": {"v1_rows": 60, "final_by_source": {"supplement": 2}, "dropped_only_dropped_words": 7}}
    t = c.steps(f, rep).loc["TOTAL"]
    assert (t["v1_rows"], t["supplement_added"], t["dropped_only_dropped_words"]) == (60, 2, 7)
    assert t["merged"] == t["after_cross_date_id_dedup"] == t["after_keyword_in_text"] == 55
    assert t["dropped_no_keyword_in_text"] == 0
    assert (t["dropped_location_empty"], t["dropped_location_non_us"], t["dropped_location_not_sure"],
            t["dropped_location_unclassified"]) == (1, 1, 1, 1)
    assert t["after_us_filter"] == 51 and t["dropped_bot"] == 50
    assert t["after_bot_filter_main"] == m["main"].sum() == 1 and m["main_rule50"].sum() == 1


def test_keyword_counts_include_no_keyword_row_and_zero_keywords():
    df = pd.DataFrame([tw(1, "us1", kws="AI|ChatGPT"), tw(2, "us1", kws="ChatGPT"), tw(3, "z", loc="London", kws=""),
                       tw(4, "us1", kws=None)])
    f = c.build_flags(df, {"us1"}, ANALYSIS)
    m = c.masks(f)
    kc = c.keyword_counts(df["v2_keywords"], {"all_v2": m["all_v2"], "main": m["main"]}).set_index("keyword")
    assert kc.loc["ChatGPT", "all_v2_matching"] == 2 and kc.loc["ChatGPT", "all_v2_only_this_keyword"] == 1
    assert kc.loc[c.NO_KW, "all_v2_matching"] == 2 and kc.loc[c.NO_KW, "main_matching"] == 0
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


def test_bot_model_features_match_predict_data_process():
    import bot_model_v2 as b
    p = pd.DataFrame([{"id": 1, "created_at": "Mon Jun 10 12:00:00 +0000 2024",
                       "user_created_at": "Mon Jun 10 02:00:00 +0000 2024", "statuses_count": 50,
                       "followers_count": 9, "friends_count": 2, "verified": None, "screen_name": "ab12",
                       "name": "A 1"},
                      {"id": 2, "created_at": "Mon Jun 10 12:00:00 +0000 2024",
                       "user_created_at": "Mon Jun 10 12:00:00 +0000 2024", "statuses_count": 1,
                       "followers_count": 0, "friends_count": 0, "verified": True, "screen_name": None,
                       "name": None}])
    f = b.features(p, lambda s: len(s) / 10)
    assert list(f.columns[1:]) == b.FEATS
    r = f.iloc[0]
    assert r["tweet_freq"] == 5 and r["followers_growth_rate"] == 0.9 and r["followers_friends_ratio"] == 3
    assert r["listed_count"] == 0 and r["listed_growth_rate"] == 0 and r["verified"] == 0
    assert (r["screen_name_length"], r["num_digits_in_screen_name"], r["name_length"], r["num_digits_in_name"]) == (4, 2, 3, 1)
    assert r["screen_name_likelihood"] == 0.4
    assert f.iloc[1]["tweet_freq"] == 10 and f.iloc[1]["verified"] == 1   # age 0 -> 0.1 h


def test_keyword_counts_fold_turkish_i_onto_the_keyword():
    df = pd.DataFrame([tw(1, "us1", kws="AI|Aİ"), tw(2, "us1", kws="agı")])
    f = c.build_flags(df, {"us1"}, ANALYSIS)
    kc = c.keyword_counts(df["v2_keywords"], {"all_v2": c.masks(f)["all_v2"]}).set_index("keyword")
    assert kc.loc["AI", "all_v2_matching"] == 1 and kc.loc["AI", "all_v2_only_this_keyword"] == 1
    assert kc.loc["AGI", "all_v2_matching"] == 1 and "Aİ" not in kc.index and "agı" not in kc.index


def test_tweets_without_keyword_in_text_are_dropped_and_not_counted_as_ai_posts():
    # 49 keyword tweets + 5 without keyword for the same author-day: 49 < 50 -> not a bot
    rows = [tw(i, "us1") for i in range(49)] + [tw(100 + i, "us1", kws=k) for i, k in enumerate(["", None, "", " ", ""])]
    df, f, m = run(rows)
    assert m["main"].sum() == 49 and m["all_v2"].sum() == 54 and m["all_v2_with_keyword"].sum() == 49
    t = c.steps(f).loc["TOTAL"]
    assert t["dropped_no_keyword_in_text"] == 5 and t["after_keyword_in_text"] == 49 and t["after_bot_filter_main"] == 49
    assert (t["after_keyword_in_text"] - t[[f"dropped_location_{x}" for x in c.LOCATION_CLASSES[1:]]].sum()
            == t["after_us_filter"])
