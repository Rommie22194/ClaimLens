import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F900-\U0001F9FF️‍]+"
)
_REPEAT = re.compile(r"([A-Za-z])\1{2,}")  # letters only: "sooooo" -> "soo", but 31,000 stays
_TRAILING_TAGS = re.compile(r"(?:\s*#\w+)+\s*$")
_SPACE = re.compile(r"\s+")

SLANG = {
    "u": "you",
    "ur": "your",
    "r": "are",
    "b4": "before",
    "bc": "because",
    "cuz": "because",
    "govt": "government",
    "pls": "please",
    "w/": "with",
    "w/o": "without",
    "tbh": "to be honest",
    "imo": "in my opinion",
}

# A hashtag right after one of these words finishes the sentence: "get vaccinated against #COVID19".
LINKING_WORDS = frozenset(
    "a about after against all and any are as at be been before by can cause caused causes during for from get "
    "had has have in into is its like my no not of on or our over than that the their this to under was were "
    "will with without your".split()
)


def drop_trailing_tags(text: str) -> str:
    """Remove topic hashtags after the end of a post. Expects links, mentions and emojis to be gone.

    Tags are kept if they complete the sentence (see LINKING_WORDS) or if nothing else is left.
    """
    body = _TRAILING_TAGS.sub("", text).rstrip()
    if not body or body.split()[-1].lower() in LINKING_WORDS:
        return text
    return body


def normalize_post(text: str, keep_trailing_tags: bool = False) -> str:
    """Turn a noisy social media post into the claim that is searched and judged.

    The Day 9-15 experiments ran before trailing hashtags were dropped, so they pass
    keep_trailing_tags=True to stay reproducible. See claimlens/hashtags.py for the comparison.
    """
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _EMOJI.sub(" ", text)
    if not keep_trailing_tags:
        text = drop_trailing_tags(text)
    text = _HASHTAG.sub(lambda m: _CAMEL.sub(" ", m.group(1)), text)
    text = _REPEAT.sub(r"\1\1", text)
    words = [SLANG.get(w.lower(), w) for w in text.split()]
    return _SPACE.sub(" ", " ".join(words)).strip()
