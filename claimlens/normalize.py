import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F900-\U0001F9FF️‍]+"
)
_REPEAT = re.compile(r"([A-Za-z])\1{2,}")  # letters only: "sooooo" -> "soo", but 31,000 stays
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


def normalize_post(text: str) -> str:
    """Turn a noisy social media post into plain text for retrieval."""
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _HASHTAG.sub(lambda m: _CAMEL.sub(" ", m.group(1)), text)
    text = _EMOJI.sub(" ", text)
    text = _REPEAT.sub(r"\1\1", text)
    words = [SLANG.get(w.lower(), w) for w in text.split()]
    return _SPACE.sub(" ", " ".join(words)).strip()
