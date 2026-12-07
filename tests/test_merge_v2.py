from datetime import datetime

import pandas as pd

import merge_v2 as m

DATE = "2024-06-10"
WS = datetime(2024, 6, 10, 12, 0, 0)


def tw(i, text, hh=15, day=10, src_cols=True):
    return {
        "id": str(i), "text": text, "createdAt": datetime(2024, 6, day, hh, 0, 0).strftime(m.CREATED_AT_FORMAT),
        "likeCount": 0, "author.id": f"a{i}", "author.location": "",
    }


def frame(rows):
    return pd.DataFrame(rows)


def test_keyword_matching_follows_token_boundaries():
    assert m.matches(m.V2_RX, "I love ChatGPT and #AI") == ["AI", "ChatGPT"]
    assert m.matches(m.V2_RX, "ChatGPT only") == ["ChatGPT"]          # GPT is not inside ChatGPT
    assert m.matches(m.V2_RX, "said the agile team") == []            # AGI not inside agile
    assert m.matches(m.V2_RX, "anti-AI movement") == ["anti-AI"]      # anti-AI is a kept V1 keyword
    assert m.matches(m.V2_RX, "Sam   Altman spoke") == ["Sam Altman"]
    assert m.matches(m.DROPPED_RX, "Gemini season and $NVDA") == ["Gemini", "NVDA"]


def test_drop_rule_only_drops_tweets_matching_only_dropped_words():
    v1 = frame([
        tw(1, "Gemini horoscope for today"),          # only dropped word -> dropped
        tw(2, "Gemini vs ChatGPT"),                   # dropped + kept -> kept
        tw(3, "genAI is everywhere"),                 # only dropped -> dropped
        tw(4, "great quoted tweet https://t.co/x"),   # no local keyword -> kept (matched elsewhere)
    ])
    supp = frame([tw(5, "$NVDA up 5%"), tw(6, "NVDA and Jensen Huang keynote")])
    r = m.merge_day(v1, supp, DATE, WS)
    ids = set(r["df"]["id"])
    assert ids == {"2", "4", "6"}
    c = r["counts"]
    assert c["dropped_only_dropped_words"] == 3
    assert c["dropped_by_word"] == {"genAI": 1, "Gemini": 1, "NVDA": 1}
    assert c["dropped_by_source"] == {"v1": 2, "supplement": 1}
    assert c["kept_no_local_keyword"] == 1


def test_nvda_only_drops_supplementary_tweets_never_v1():
    # V1 never searched NVDA: a V1 tweet showing only NVDA was matched by a V1 keyword we
    # cannot see (quoted tweet, link), so it stays; the same text from the supplement goes
    v1 = frame([tw(1, "$NVDA earnings beat https://t.co/x")])
    supp = frame([tw(2, "$NVDA earnings beat", hh=13)])
    r = m.merge_day(v1, supp, DATE, WS)
    assert list(r["df"]["id"]) == ["1"]
    assert r["counts"]["dropped_by_source"] == {"v1": 0, "supplement": 1}
    assert r["counts"]["dropped_by_word"]["NVDA"] == 1


def test_supplement_is_cut_to_date_and_window_and_deduped_against_v1():
    v1 = frame([tw(1, "AI news")])
    supp = frame([
        tw(1, "AI news"),                    # already in V1
        tw(2, "Llama 3 release", hh=13),     # in window
        tw(3, "Llama 3 release", hh=11),     # same day, before window start -> cut
        tw(4, "Llama 3 release", day=9),     # other day -> cut
        tw(2, "Llama 3 release", hh=13),     # duplicate within supplement
    ])
    r = m.merge_day(v1, supp, DATE, WS)
    assert list(r["df"]["id"]) == ["1", "2"]
    assert list(r["df"]["source"]) == ["v1", "supplement"]
    c = r["counts"]
    assert (c["supp_rows_unique"], c["supp_already_in_v1"], c["supp_before_window"], c["supp_off_date"]) == (4, 1, 1, 1)
    assert c["final_by_source"] == {"v1": 1, "supplement": 1}


def test_v1_tweets_are_never_window_cut():
    v1 = frame([tw(1, "AI at dawn", hh=3)])  # before the window start but part of V1
    r = m.merge_day(v1, frame([tw(9, "x", hh=13)]).iloc[0:0], DATE, WS)
    assert list(r["df"]["id"]) == ["1"]
