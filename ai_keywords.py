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

ADDED_V2 = NEVER_CRAWLED_V1 + [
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

DROPPED_V2 = ["genAI", "Gemini"]

KEYWORDS_V2 = [kw for kw in KEYWORDS_V1 if kw not in DROPPED_V2] + ADDED_V2
