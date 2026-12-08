"""
Versioned AI keyword lists for the Twitter side of the AI-attitudes paper.

V1 = the 26 keywords the formal crawl actually used (decoded from tweet_crawler.log on
     google-server; NVDA, Llama, Sam Altman, etc. were commented out in config.py then).
V2 = the revised full set: V1 - DROPPED_V2 + ADDED_V2.

The supplementary crawl searches ADDED_V2 and excludes every V1 keyword, inside the
same per-date time window as the V1 crawl, so it only returns tweets the V1 crawl could
not have returned. V1 + supplement (deduped by tweet id) then approximates one V2-style
search over that window.

DROPPED_V2 words are not removed by the crawl; they are applied locally afterwards:
a tweet is dropped only if every keyword it matches is in DROPPED_V2.

Some ADDED_V2 entries contain a V1 token (e.g. "kimi AI" contains "AI"), so the
supplementary crawl returns nothing for them. They are kept on purpose so the Twitter
and Weibo lists stay matched and comparable.
"""

KEYWORDS_V1 = [
    "AI",
    "artificial intelligence",
    "AGI",
    "LLM",
    "large language model",
    "genAI",
    "anti-AI",
    "OpenAI",
    "Anthropic",
    "Nvidia",
    "Cursor",
    "Mistral",
    "Perplexity",
    "GPT",
    "Claude",
    "Gemini",
    "Grok",
    "Deepseek",
    "Qwen",
    "Doubao",
    "Midjourney",
    "Codex",
    "ChatGPT",
    "Copilot",
    "RLHF",
    "vibe coding",
]

# Listed in the old example config but never actually crawled
NEVER_CRAWLED_V1 = [
    "Llama",
    "Stable Diffusion",
    "CharacterAI",
    "Feifei Li",
    "Andrej Karpathy",
    "LeCun",
    "NVDA",
    "Sam Altman",
]

# NVDA was planned but dropped on both platforms (2026-12-07): mostly stock chatter.
# It was in the supplementary query for the first ~60 calls; tweets matching only NVDA
# match no V2 keyword and are removed by local matching.
NOT_ADDED_V2 = ["NVDA"]

ADDED_V2 = [kw for kw in NEVER_CRAWLED_V1 if kw not in NOT_ADDED_V2] + [
    "Deepmind",
    "kimi AI",
    "Moonshot AI",
    "Volcano Engine",
    "Tencent Yuanbao",
    "Kling AI",
    "Replika AI",
    "Geoffrey Hinton",
    "Openrouter",
    "Yann LeCun",
    "AI Agent",
    "language agent",
    "ChatGLM",
    "Zhipu AI",
    "Dreamina",
    "Baidu Ernie",
    "Jensen Huang",
    "Wenfeng Liang",
]

# genAI was dropped at first, then restored (2026-12-08): V1 holds 18,793 on-topic
# genAI-only tweets. The supplementary query excluded it as a V1 word, so V1 covers it.
DROPPED_V2 = ["Gemini"]

KEYWORDS_V2 = [kw for kw in KEYWORDS_V1 if kw not in DROPPED_V2] + ADDED_V2

# twitterapi.io rejects queries over 512 characters. To keep one query per date:
# 1) words that cannot return anything once V1 is excluded are left out of the query
#    (they stay in KEYWORDS_V2 for local matching);
# 2) only the V1 words that actually co-occur with the query words are excluded.
#    Measured on the V1 crawl (2,924,416 on-date tweets, 2026-12-07): dropping the 10
#    other exclusions lets back 88 V1 tweets over all 39 dates, removed by id dedup.
NOT_QUERIED_V2 = {
    "kimi AI": "contains V1 keyword AI",
    "Moonshot AI": "contains V1 keyword AI",
    "Kling AI": "contains V1 keyword AI",
    "Replika AI": "contains V1 keyword AI",
    "AI Agent": "contains V1 keyword AI",
    "Zhipu AI": "contains V1 keyword AI",
    "Yann LeCun": "subsumed by LeCun",
}
QUERY_WORDS_V2 = [kw for kw in ADDED_V2 if kw not in NOT_QUERIED_V2]
QUERY_EXCLUDE_V2 = [
    "AI", "artificial intelligence", "AGI", "LLM", "genAI", "OpenAI", "Nvidia", "Mistral",
    "GPT", "Claude", "Gemini", "Grok", "Deepseek", "Qwen", "Midjourney", "ChatGPT",
]
assert set(QUERY_EXCLUDE_V2) <= set(KEYWORDS_V1)
