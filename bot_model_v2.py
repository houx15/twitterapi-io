"""
Bot robustness check with the previous bot algorithm: the random forest in Adroit
~/bot-detection (random_forest.py / predict.py; BotometerLite features, Yang et al. 2020,
trained on cresci, celebrity, botometer-feedback, political-bots).

The twitterapi.io crawl has every input of that model except listed_count, so listed_count
and listed_growth_rate are set to 0. Checked on the model's own validation sets (botwiki,
midterm, gilani, cresci-rtbust; 54,413 accounts): AUC 0.948 original vs 0.949 with listed = 0,
labels agree on 98.5% of accounts. A model retrained without the two listed features (same
hyperparameters) is also scored and saved (AUC 0.950) as a second check.

Features follow predict_data_process.py: counts from the author object on the tweet,
user_age = tweet time - account creation (hours, 0 -> 0.1), rates = count / user_age.

    # 1. google-server: author fields for the US tweets (parquet_clean_v2/flags.parquet)
    python bot_model_v2.py profiles
    # 2. Adroit (scp bot_profiles.parquet over; needs ~/bot-detection and its env)
    python bot_model_v2.py predict --profiles ~/bot_profiles.parquet --out ~/bot_predictions.parquet \
        --train_dir ~/bot_check_data
    # 3. google-server: scp bot_predictions.parquet to parquet_clean_v2/, then clean_v2.py run
"""

import json
import os
import sys
from pathlib import Path

import fire
import pandas as pd

FEATS = ["statuses_count", "followers_count", "friends_count", "listed_count", "verified", "tweet_freq",
         "followers_growth_rate", "friends_growth_rate", "listed_growth_rate", "followers_friends_ratio",
         "screen_name_length", "num_digits_in_screen_name", "name_length", "num_digits_in_name",
         "screen_name_likelihood"]
NO_LISTED = [f for f in FEATS if "listed" not in f]
TWEET_TIME_FMT = "%a %b %d %H:%M:%S %z %Y"


def profile_row(t: dict) -> dict:
    a = t.get("author") or {}
    return {"id": str(t.get("id")), "created_at": t.get("createdAt"), "user_created_at": a.get("createdAt"),
            "statuses_count": a.get("statusesCount"), "followers_count": a.get("followers"),
            "friends_count": a.get("following"), "verified": a.get("isVerified"),
            "screen_name": a.get("userName"), "name": a.get("name"), "is_automated": a.get("isAutomated")}


def features(p: pd.DataFrame, likelihood) -> pd.DataFrame:
    """Pure: profile rows -> model features, as in bot-detection/predict_data_process.py (listed = 0)."""
    f = pd.DataFrame({"id": p["id"].astype(str)})
    for c in ("statuses_count", "followers_count", "friends_count"):
        f[c] = pd.to_numeric(p[c], errors="coerce").fillna(0).astype(float)
    f["listed_count"] = 0.0
    f["verified"] = p["verified"].fillna(False).astype(bool).astype(int)
    t = pd.to_datetime(p["created_at"], format=TWEET_TIME_FMT, utc=True)
    u = pd.to_datetime(p["user_created_at"], format=TWEET_TIME_FMT, utc=True)
    age = (t - u).dt.total_seconds() / 3600
    age = age.mask(age == 0, 0.1)
    f["tweet_freq"] = f["statuses_count"] / age
    f["followers_growth_rate"] = f["followers_count"] / age
    f["friends_growth_rate"] = f["friends_count"] / age
    f["listed_growth_rate"] = 0.0
    f["followers_friends_ratio"] = f["followers_count"] / (f["friends_count"] + 1)
    sn, nm = p["screen_name"].fillna("").astype(str), p["name"].fillna("").astype(str)
    f["screen_name_length"] = sn.str.len()
    f["num_digits_in_screen_name"] = sn.map(lambda x: sum(ch.isdigit() for ch in x))
    f["name_length"] = nm.str.len()
    f["num_digits_in_name"] = nm.map(lambda x: sum(ch.isdigit() for ch in x))
    f["screen_name_likelihood"] = sn.map(likelihood)
    return f


def profiles(out: str = None):
    """google-server: author fields of every live US tweet, read from the raw jsonl."""
    from merge_v2 import BASE, SUPP

    clean = BASE / "parquet_clean_v2"
    out = Path(out) if out else clean / "bot_profiles.parquet"
    fl = pd.read_parquet(clean / "flags.parquet", columns=["id", "date", "location_class"], engine="fastparquet")
    fl = fl[fl["location_class"].eq("us")].drop_duplicates("id")
    rows = []
    for date, ids in fl.groupby("date")["id"]:
        need = set(ids)
        for path in (BASE / "tweet_data" / f"tweets_{date}.jsonl", SUPP / "tweet_data" / f"tweets_{date}.jsonl",
                     SUPP / "gapfill" / f"tweets_{date}.jsonl"):
            if not path.exists():
                continue
            with open(path) as fh:
                for line in fh:
                    t = json.loads(line)
                    if str(t.get("id")) in need:
                        need.discard(str(t.get("id")))
                        rows.append({**profile_row(t), "date": date})
        print(f"{date}: {len(ids)} US tweets, {len(need)} not found in raw jsonl", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out, engine="fastparquet", index=False)
    print(f"{len(df)} of {len(fl)} US tweets -> {out}")


def predict(profiles: str, out: str, train_dir: str, bot_dir: str = "~/bot-detection"):
    """Adroit: original model (listed = 0) + model retrained without the listed features."""
    import joblib
    from sklearn.ensemble import RandomForestClassifier

    bot_dir = os.path.expanduser(bot_dir)
    sys.path.insert(0, bot_dir)
    os.chdir(bot_dir)
    from bigram_calculator import calculate_screen_name_likelihood
    import random_forest as rf
    from configs import BASE_DIR

    p = pd.read_parquet(os.path.expanduser(profiles), engine="fastparquet")
    f = features(p, calculate_screen_name_likelihood)
    bad = f[FEATS].isna().any(axis=1)
    print(f"{len(f)} tweets, {int(bad.sum())} with a missing feature (left unscored)")

    model = joblib.load(os.path.join(BASE_DIR, "models", "random_forest_model.pkl"))
    rf.DATASET_DIR = os.path.expanduser(train_dir)
    train, _ = rf.load_data()
    params = {k: model.get_params()[k] for k in ("max_depth", "min_samples_split", "min_samples_leaf", "max_features")}
    retrained = RandomForestClassifier(n_estimators=100, random_state=0, **params)
    retrained.fit(train[NO_LISTED].fillna(0), train["is_bot"].astype(int))

    res = pd.DataFrame({"id": f["id"], "is_automated": p["is_automated"].fillna(False).astype(bool)})
    for name, m, cols in (("rf", model, FEATS), ("rf_nolisted", retrained, NO_LISTED)):
        prob = pd.Series(float("nan"), index=f.index)
        prob[~bad] = m.predict_proba(f.loc[~bad, cols])[:, 1]
        res[f"{name}_prob"] = prob
        res[f"{name}_bot"] = prob.ge(0.5)
    res.to_parquet(os.path.expanduser(out), engine="fastparquet", index=False)
    print(res[["rf_bot", "rf_nolisted_bot", "is_automated"]].mean().round(4).to_dict(),
          "agreement rf vs rf_nolisted", round((res["rf_bot"] == res["rf_nolisted_bot"]).mean(), 4))


if __name__ == "__main__":
    fire.Fire({"profiles": profiles, "predict": predict})
