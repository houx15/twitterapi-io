"""
Classify the location strings of supplementary-crawl authors that the V1 US classification
never saw (merge_v2.py locations -> unseen_locations.json), with the V1 method unchanged:

  1. rules (on Adroit, needs geotext): bot-detection/non_us_user_analysis.py location_identification
  2. strings the rules leave undecided -> gpt-5-mini with the V1 prompt (copied verbatim from
     bot-detection/llm_analysis.py LLMBatch.prompt_composer): 0 cannot tell / 1 US / 2 not US

V1 called gpt-5-mini through the OpenAI batch API. Here the same model and prompt go through
OpenRouter (openai/gpt-5-mini, provider pinned to OpenAI), twice per string: the first answer
is the label, as in V1; the second only measures how stable the answers are.

    # Adroit
    cd ~/bot-detection && python ~/location_v2.py rules --locations ~/unseen_locations.json --out ~/location_v2/rules.json
    # google-server (key from ai-attitudes-social-media/config.py)
    python location_v2.py llm --rules /mnt/.../location_v2/rules.json --out /mnt/.../location_v2

Output of `llm` (in --out): llm.jsonl (one line per undecided string, raw answers) and
result.json ({"us", "non_us", "not_sure"} final + counts + agreement between repeats).
"""

import importlib.util
import json
import os
import re
import sys
import time

import fire

LABELS = {0: "not_sure", 1: "us", 2: "non_us"}
V1_PROMPT = """Here is a Twitter user's self-entered location. Is this user in the USA?

Please reply with only one number:
0: cannot tell, or this is not a valid location on the Earth

1: possibly in the USA

2: not in the USA

Please reply with only one number, and avoid any other text.
"""
CONFIG = os.path.expanduser("~/ai-attitudes-social-media/config.py")


def rules(locations: str, out: str, bot_dir: str = "~/bot-detection"):
    bot_dir = os.path.expanduser(bot_dir)
    sys.path.insert(0, bot_dir)
    os.chdir(bot_dir)
    import non_us_user_analysis as r
    from llm_analysis import LLMBatch

    assert LLMBatch.prompt_composer(None) == V1_PROMPT, "V1 prompt changed in bot-detection"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    r.location_identification(location_file=os.path.abspath(os.path.expanduser(locations)), output_file=out)
    print({key: len(v) for key, v in json.load(open(out)).items()})


def parse(answer):
    m = re.search(r"[012]", answer or "")
    return int(m.group()) if m else None


def ask(client, model, location, retries=6):
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": V1_PROMPT},
                          {"role": "user", "content": f"Location: {location}\nAnswer:"}],
                extra_body={"provider": {"order": ["openai"], "allow_fallbacks": False}},
            )
            return r.choices[0].message.content
        except Exception as e:  # noqa: BLE001 - network/rate errors: back off and retry
            print(f"  retry {attempt + 1} for {location!r}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(2 ** attempt)
    return None


def llm(rules: str, out: str, model: str = "openai/gpt-5-mini", repeats: int = 2, limit: int = None):
    from openai import OpenAI

    spec = importlib.util.spec_from_file_location("labelling_config", CONFIG)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    client = OpenAI(api_key=cfg.OPENROUTER_API_KEY, base_url=cfg.OPENROUTER_BASE_URL)

    r = json.load(open(rules))
    todo = sorted(r["undecided"])[:limit]
    os.makedirs(out, exist_ok=True)
    llm_file = os.path.join(out, "llm.jsonl")
    done = {}
    if os.path.exists(llm_file):
        for line in open(llm_file):
            row = json.loads(line)
            done[row["location"]] = row
    with open(llm_file, "a") as f:
        for i, loc in enumerate(todo):
            if loc in done and None not in done[loc]["codes"]:
                continue
            answers = [ask(client, model, loc) for _ in range(repeats)]
            codes = [parse(a) for a in answers]
            row = {"location": loc, "answers": answers, "codes": codes, "label": LABELS.get(codes[0], "not_sure")}
            done[loc] = row
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
    if limit is not None:
        for loc in todo:
            print(done[loc])
        return

    rows = [done[loc] for loc in r["undecided"]]
    final = {key: set(r[key]) for key in ("us", "non_us", "not_sure")}
    for row in rows:
        final[row["label"]].add(row["location"])
    valid = [row for row in rows if None not in row["codes"]]
    result = {
        **{key: sorted(v) for key, v in final.items()},
        "counts": {
            "rules": {key: len(v) for key, v in r.items()},
            "llm": {lab: sum(1 for row in rows if row["label"] == lab) for lab in LABELS.values()},
            "llm_unparsed_first_answer": sum(1 for row in rows if row["codes"][0] is None),
            "final": {key: len(v) for key, v in final.items()},
        },
        "llm_agreement_between_repeats": round(
            sum(1 for row in valid if len(set(row["codes"])) == 1) / len(valid), 4) if valid else None,
        "model": model,
    }
    json.dump(result, open(os.path.join(out, "result.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps({key: result[key] for key in ("counts", "llm_agreement_between_repeats")}, indent=2))


if __name__ == "__main__":
    fire.Fire({"rules": rules, "llm": llm})
