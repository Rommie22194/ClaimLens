import argparse
import hashlib
import json
import random
import statistics
import urllib.request
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from claimlens.schema import Claim, Evidence, Verdict

# Pinned to a commit so the data cannot change under us; the checksum is verified on every load.
CLIMATE_FEVER_COMMIT = "03de61617b10a5c1935f8e08bb0e8ac1ee775356"
CLIMATE_FEVER_URL = (
    f"https://raw.githubusercontent.com/tdiggelm/climate-fever-dataset/{CLIMATE_FEVER_COMMIT}"
    "/dataset/climate-fever.jsonl"
)
CLIMATE_FEVER_SHA256 = "8a4b9032d861be482ffb49dddfd283ffa6089e654f1e968040011882c5eb6e0b"
SPLIT_SEED = 13
DEV_FRACTION = 0.3
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_PATH = RAW_DIR / "climate-fever.jsonl"
CORPUS_PATH = RAW_DIR / "climate-fever-corpus.jsonl"


def download(path: Path = RAW_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CLIMATE_FEVER_URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != CLIMATE_FEVER_SHA256:
        raise ValueError(f"{path} has SHA-256 {digest}, expected {CLIMATE_FEVER_SHA256}. Delete it and rerun.")
    return path


def parse_climate_fever(lines) -> tuple[list[Claim], list[Evidence]]:
    """Parse Climate-FEVER JSON lines into claims and a deduplicated evidence corpus.

    Gold evidence for a claim is every candidate sentence labeled SUPPORTS or REFUTES.
    """
    claims, corpus = [], {}
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        gold = []
        for ev in row["evidences"]:
            corpus.setdefault(ev["evidence_id"], Evidence(ev["evidence_id"], ev["article"], ev["evidence"]))
            if ev["evidence_label"] != Verdict.NOT_ENOUGH_INFO:
                gold.append(ev["evidence_id"])
        claims.append(Claim(row["claim_id"], row["claim"], Verdict(row["claim_label"]), tuple(gold)))
    return claims, list(corpus.values())


def load_climate_fever(path: Path = RAW_PATH) -> tuple[list[Claim], list[Evidence]]:
    with open(download(path), encoding="utf-8") as f:
        return parse_climate_fever(f)


def split_claims(
    claims: list[Claim], dev_fraction: float = DEV_FRACTION, seed: int = SPLIT_SEED
) -> tuple[list[Claim], list[Claim]]:
    """Split claims into (dev, test), stratified by label. The result does not depend on input order."""
    rng = random.Random(seed)
    dev, test = [], []
    for label in sorted({c.label for c in claims}, key=lambda v: v.value):
        group = sorted((c for c in claims if c.label == label), key=lambda c: c.id)
        rng.shuffle(group)
        cut = round(len(group) * dev_fraction)
        dev += group[:cut]
        test += group[cut:]
    return dev, test


def select_split(claims: list[Claim], split: str) -> list[Claim]:
    if split == "all":
        return claims
    dev, test = split_claims(claims)
    return {"dev": dev, "test": test}[split]


def write_corpus(corpus: list[Evidence], path: Path = CORPUS_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for ev in corpus:
            f.write(json.dumps(asdict(ev), ensure_ascii=False) + "\n")


def stats(claims: list[Claim], corpus: list[Evidence]) -> dict:
    labels = Counter(c.label.value for c in claims)
    gold_counts = Counter(len(c.evidence_ids) for c in claims)
    return {
        "claims": len(claims),
        "claim_labels": dict(labels.most_common()),
        "claims_with_gold_evidence": sum(1 for c in claims if c.evidence_ids),
        "gold_evidence_per_claim": dict(sorted(gold_counts.items())),
        "corpus_passages": len(corpus),
        "corpus_articles": len({e.title for e in corpus}),
        "median_claim_words": statistics.median(len(c.text.split()) for c in claims),
        "median_evidence_words": statistics.median(len(e.text.split()) for e in corpus),
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="claimlens.data", description="Prepare the Climate-FEVER dataset.")
    parser.add_argument("command", choices=["prepare", "stats"])
    args = parser.parse_args()

    claims, corpus = load_climate_fever()
    if args.command == "prepare":
        write_corpus(corpus)
        print(f"Wrote {len(corpus)} passages to {CORPUS_PATH}")
    else:
        print(json.dumps(stats(claims, corpus), indent=2))


if __name__ == "__main__":
    main()
