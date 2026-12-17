"""CoVERT: 300 real COVID-19 tweets with crowdsourced verdicts and evidence (Mohr, Wuehrl and Klinger,
LREC 2022). Run: python -m claimlens.covert

Each tweet has three annotations, each a label, a URL and an evidence snippet. The corpus is every
distinct snippet across all tweets, so retrieval is closed-corpus, as with Climate-FEVER. A tweet's
gold evidence is its own snippets labeled SUPPORTS or REFUTES.

Annotations are CC BY-SA; tweets are shared under Twitter's terms. The data is downloaded, never
committed.
"""

import hashlib
import json
import statistics
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from claimlens.data import RAW_DIR
from claimlens.evaluate import RESULTS_DIR
from claimlens.schema import Claim, Evidence, Verdict

COVERT_URL = ("https://www.ims.uni-stuttgart.de/documents/ressourcen/korpora/bioclaim/"
              "mohr-wuehrl-klinger-2022_covert.zip")
COVERT_SHA256 = "327ca7b2c105c7cb2f56ca10b236a8c84f192aaa0bccac6e517e53640e4bfb89"
COVERT_PATH = RAW_DIR / "covert.zip"
COVERT_MEMBER = "CoVERT_FC_annotations.jsonl"
LABELS = {"SUPPORTS": Verdict.SUPPORTS, "REFUTES": Verdict.REFUTES, "NOT ENOUGH INFO": Verdict.NOT_ENOUGH_INFO}


def download(path: Path = COVERT_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(COVERT_URL, path)
        except urllib.error.URLError as err:
            # The server omits an intermediate certificate, so Python's TLS check can fail where
            # curl and browsers succeed. Verification stays on, and the checksum below still applies.
            raise RuntimeError(f"Download failed ({err.reason}). Run: curl -L -o {path} {COVERT_URL}") from err
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != COVERT_SHA256:
        raise ValueError(f"{path} has SHA-256 {digest}, expected {COVERT_SHA256}. Delete it and rerun.")
    return path


def source(url) -> str:
    """The site an evidence snippet came from; Google redirect links are unwrapped. Some URLs are missing."""
    if not isinstance(url, str):
        return ""
    parsed = urlparse(url)
    target = parse_qs(parsed.query).get("url")
    return urlparse(target[0]).netloc if parsed.netloc.endswith("google.com") and target else parsed.netloc


def parse_covert(lines) -> tuple[list[Claim], list[Evidence]]:
    """Tweets become claims; distinct snippets become the corpus, numbered in first-seen order.

    Annotations without a text snippet (mostly NOT ENOUGH INFO) add nothing to the corpus.
    """
    claims, corpus = [], {}
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        gold = []
        for label, url, text, _annotator in row["evidence"]:
            if not isinstance(text, str) or not text.strip():
                continue
            text = " ".join(text.split())
            if text not in corpus:
                corpus[text] = Evidence(f"covert:{len(corpus)}", source(url), text)
            if LABELS[label] is not Verdict.NOT_ENOUGH_INFO and corpus[text].id not in gold:
                gold.append(corpus[text].id)
        claims.append(Claim(row["id"], row["claim"], LABELS[row["label"]], tuple(gold)))
    return claims, list(corpus.values())


def read_rows(path: Path = COVERT_PATH) -> list[str]:
    with zipfile.ZipFile(download(path)) as z:
        return z.read(COVERT_MEMBER).decode("utf-8").splitlines()


def load_covert(path: Path = COVERT_PATH) -> tuple[list[Claim], list[Evidence]]:
    return parse_covert(read_rows(path))


def agreement(lines) -> dict[int, int]:
    """How many distinct labels the three annotators gave, counted over tweets."""
    rows = [json.loads(line) for line in lines if line.strip()]
    return dict(sorted(Counter(len({e[0] for e in r["evidence"]}) for r in rows).items()))


def stats(claims: list[Claim], corpus: list[Evidence], lines) -> dict:
    words = lambda texts: statistics.median(len(t.split()) for t in texts)
    return {
        "tweets": len(claims),
        "labels": dict(Counter(c.label.value for c in claims).most_common()),
        "tweets_with_gold_evidence": sum(1 for c in claims if c.evidence_ids),
        "distinct_labels_per_tweet": agreement(lines),
        "corpus_snippets": len(corpus),
        "corpus_sources": len({e.title for e in corpus}),
        "median_tweet_words": words(c.text for c in claims),
        "median_snippet_words": words(e.text for e in corpus),
        "snippets_over_200_words": sum(len(e.text.split()) > 200 for e in corpus),
        "tweets_with_mention": sum("@username" in c.text for c in claims),
        "tweets_with_url": sum("http" in c.text for c in claims),
        "tweets_with_hashtag": sum("#" in c.text for c in claims),
    }


def main() -> None:
    lines = read_rows()
    claims, corpus = parse_covert(lines)
    result = stats(claims, corpus, lines)
    (RESULTS_DIR / "covert_stats.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
