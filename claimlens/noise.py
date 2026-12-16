"""Seeded social-media noise: turn a clean claim into a tweet-like post.

Each noise type can be switched on alone, so the experiment can measure which kind of noise hurts
most. The same text, seed and types always give the same post.

| type    | what it does                                              | can the rule normalizer undo it? |
| ------- | --------------------------------------------------------- | -------------------------------- |
| surface | emojis, an @mention, a t.co link                          | yes                              |
| hashtag | two words become #CamelCase; topical hashtags are added   | split yes, added tags no         |
| slang   | "you" -> "u", "because" -> "bc"; "lol"/"smh" interjections | slang yes, interjections no      |
| typo    | character typos and stretched vowels ("waaay")             | no (stretching only partly)      |
| case    | lowercase post, one word in ALL CAPS                      | no                               |
"""

import argparse
import random
import re
import string
from dataclasses import replace

from claimlens.schema import Claim

NOISE_TYPES = ("surface", "hashtag", "slang", "typo", "case")

EMOJIS = ("🌍", "🔥", "😡", "😂", "🙄", "💯", "😱", "👀", "🤔", "❄️")
TOPIC_TAGS = ("#ClimateChange", "#GlobalWarming", "#ClimateHoax", "#ClimateScam", "#climate", "#science")
INTERJECTIONS = ("lol", "omg", "smh", "ngl", "bruh", "fr")
TO_SLANG = {
    "you": "u", "your": "ur", "are": "r", "before": "b4", "because": "bc",
    "government": "govt", "please": "pls", "with": "w/", "without": "w/o",
}
KEYBOARD_NEIGHBORS = {
    "a": "qs", "b": "vn", "c": "xv", "d": "sf", "e": "wr", "f": "dg", "g": "fh", "h": "gj", "i": "uo",
    "j": "hk", "k": "jl", "l": "k", "m": "n", "n": "bm", "o": "ip", "p": "o", "q": "w", "r": "et",
    "s": "ad", "t": "ry", "u": "yi", "v": "cb", "w": "qe", "x": "zc", "y": "tu", "z": "x",
}
_WORD = re.compile(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)$")


def _parts(token: str):
    """Split a token into (prefix, letters, suffix), or None if it is not a plain word."""
    m = _WORD.match(token)
    return m.groups() if m else None


def _eligible(tokens: list[str], min_len: int = 4) -> list[int]:
    return [i for i, t in enumerate(tokens) if (p := _parts(t)) and len(p[1]) >= min_len]


def _typo(word: str, rng: random.Random) -> str:
    i = rng.randrange(1, len(word) - 1)
    edit = rng.choice(("swap", "drop", "double", "neighbor"))
    if edit == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if edit == "drop":
        return word[:i] + word[i + 1:]
    if edit == "double":
        return word[:i] + word[i] + word[i:]
    near = KEYBOARD_NEIGHBORS.get(word[i].lower(), word[i])
    return word[:i] + rng.choice(near) + word[i + 1:]


def _add_typos(tokens: list[str], rng: random.Random) -> None:
    candidates = _eligible(tokens)
    if not candidates:
        return
    chosen = [i for i in candidates if rng.random() < 0.1] or [rng.choice(candidates)]
    for i in chosen:
        pre, word, post = _parts(tokens[i])
        tokens[i] = pre + _typo(word, rng) + post
    vowels = [i for i in candidates if re.search(r"[aeiou]", tokens[i])]
    if vowels and rng.random() < 0.5:
        i = rng.choice(vowels)
        tokens[i] = re.sub(r"([aeiou])", lambda m: m.group(1) * rng.randint(3, 5), tokens[i], count=1)


def _add_slang(tokens: list[str], rng: random.Random) -> list[str]:
    for i, t in enumerate(tokens):
        if (p := _parts(t)) and p[1].lower() in TO_SLANG:
            tokens[i] = p[0] + TO_SLANG[p[1].lower()] + p[2]
    word = rng.choice(INTERJECTIONS)
    return [word] + tokens if rng.random() < 0.6 else tokens + [word]


def _add_hashtags(tokens: list[str], rng: random.Random) -> list[str]:
    pairs = [i for i in range(len(tokens) - 1)
             if (a := _parts(tokens[i])) and (b := _parts(tokens[i + 1]))
             and not a[2] and not b[0] and len(a[1]) >= 3 and len(b[1]) >= 3]
    if pairs:
        i = rng.choice(pairs)
        a, b = _parts(tokens[i]), _parts(tokens[i + 1])
        tokens[i:i + 2] = [a[0] + "#" + a[1].capitalize() + b[1].capitalize() + b[2]]
    return tokens + rng.sample(TOPIC_TAGS, rng.randint(1, 2))


def _add_surface(tokens: list[str], rng: random.Random) -> list[str]:
    for _ in range(rng.randint(1, 3)):
        tokens.insert(rng.randint(1, len(tokens)), rng.choice(EMOJIS))
    if rng.random() < 0.5:
        tokens.insert(0, f"@user{rng.randint(100, 9999)}")
    link = "".join(rng.choices(string.ascii_letters + string.digits, k=10))
    return tokens + [f"https://t.co/{link}"]


def _change_case(tokens: list[str], rng: random.Random) -> list[str]:
    tokens = [t.lower() for t in tokens]
    if candidates := _eligible(tokens):
        i = rng.choice(candidates)
        tokens[i] = tokens[i].upper()
    return tokens


def add_noise(text: str, seed, types=NOISE_TYPES) -> str:
    """Return a noisy version of `text`. Word edits come first, insertions last."""
    unknown = set(types) - set(NOISE_TYPES)
    if unknown:
        raise ValueError(f"unknown noise types: {sorted(unknown)}")
    rng = random.Random(f"{seed}")
    tokens = text.split()
    if "case" in types:
        tokens = _change_case(tokens, rng)
    if "typo" in types:
        _add_typos(tokens, rng)
    if "slang" in types:
        tokens = _add_slang(tokens, rng)
    if "hashtag" in types:
        tokens = _add_hashtags(tokens, rng)
    if "surface" in types:
        tokens = _add_surface(tokens, rng)
    return " ".join(tokens)


def noisy_claims(claims: list[Claim], seed: int = 0, types=NOISE_TYPES) -> list[Claim]:
    """Same claims, labels and gold evidence; only the text gets noise. Each claim has its own stream."""
    return [replace(c, text=add_noise(c.text, f"{seed}:{c.id}", types)) for c in claims]


def main() -> None:
    from claimlens.normalize import normalize_post

    parser = argparse.ArgumentParser(prog="claimlens.noise", description="Turn a clean claim into a noisy post.")
    parser.add_argument("text", nargs="?", help="Claim to add noise to. Omit to show dev examples.")
    parser.add_argument("--seed", default="0")
    parser.add_argument("--types", nargs="+", choices=NOISE_TYPES, default=list(NOISE_TYPES))
    args = parser.parse_args()

    if args.text:
        texts = [(args.seed, args.text)]
    else:
        from claimlens.data import load_climate_fever, select_split

        dev = select_split(load_climate_fever()[0], "dev")
        texts = [(f"{args.seed}:{c.id}", c.text) for c in dev[:5]]
    for seed, text in texts:
        noisy = add_noise(text, seed, args.types)
        print(f"clean:      {text}\nnoisy:      {noisy}\nnormalized: {normalize_post(noisy)}\n")


if __name__ == "__main__":
    main()
