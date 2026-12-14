# ClaimLens

**Evidence-grounded fact-checking of social media posts with Retrieval-Augmented Generation (RAG).**

Social media posts are short, noisy, and full of hashtags, emojis, slang, and links.
Misinformation spreads fast in this format, but most fact-checking systems are built and tested
on clean, well-written claims. ClaimLens takes a raw post, turns it into a checkable claim,
retrieves evidence, and returns a verdict (`SUPPORTS`, `REFUTES`, or `NOT_ENOUGH_INFO`) with the
evidence it used, so every answer can be traced back to a source.

> **Status:** Day 1 of 20. Retrieval and post normalization work today.
> Progress is tracked day by day in [ROADMAP.md](ROADMAP.md).

## Research question

> How much does social-media noise hurt retrieval-augmented fact-checking, and how much of that
> loss does claim normalization recover?

The experiment compares four input conditions (clean claim, noisy post, rule-normalized post,
LLM-normalized post) across three retrievers (BM25, dense, hybrid) on the Climate-FEVER
benchmark. Results will appear in the table below as the project progresses.

| Input | BM25 Recall@5 | Dense Recall@5 | Hybrid Recall@5 | Verdict macro-F1 |
| --- | --- | --- | --- | --- |
| Clean claim | Day 3 | Day 4 | Day 5 | Day 7 |
| Noisy post | Day 9 | Day 9 | Day 9 | Day 9 |
| Rule-normalized | Day 11 | Day 11 | Day 11 | Day 11 |
| LLM-normalized | Day 11 | Day 11 | Day 11 | Day 11 |

## How it works

```
 social media post
        |
        v
 [1] Normalize      remove URLs, @mentions, emojis; split #CamelCaseHashtags; expand slang
        |
        v
 [2] Retrieve       BM25 (now)  ->  dense + hybrid + reranker (Days 4-5)
        |
        v
 [3] Verify         LLM reads the top evidence and outputs a verdict with citations (Day 6)
        |
        v
 verdict + evidence IDs
```

| Module | Purpose |
| --- | --- |
| `claimlens/schema.py` | Core data types: `Claim`, `Evidence`, `Hit`, `Verdict` |
| `claimlens/normalize.py` | Rule-based cleanup of noisy social media text |
| `claimlens/retrieve.py` | Corpus loading and BM25 retrieval |
| `claimlens/__main__.py` | Command-line interface |
| `data/sample_corpus.jsonl` | 12 short climate facts for a quick demo without downloads |

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/<your-username>/claimlens.git
cd claimlens
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Retrieve evidence for a noisy post:

```bash
python -m claimlens search "lol volcanoes emit WAY more CO2 than humans 🌋 #ClimateScam https://t.co/x" -k 2
```

Output:

```
Query: lol volcanoes emit WAY more CO2 than humans Climate Scam

[1] ev006 (7.11) Volcanoes and CO2
    Volcanoes emit roughly 0.3 to 0.4 billion tonnes of carbon dioxide per year, less than one percent of the emissions produced by human activity.

[2] ev007 (4.16) Scientific consensus
    Multiple studies of peer-reviewed climate research find that over 97 percent of publishing climate scientists agree that recent warming is caused by humans.
```

Options:

| Flag | Meaning |
| --- | --- |
| `-k N` | Number of evidence passages to return (default 3) |
| `--corpus PATH` | Use your own corpus (JSON Lines with `id`, `title`, `text`) |
| `--raw` | Search with the post as-is, without normalization (useful for comparison) |

## Running tests

```bash
python -m pytest -q
```

## Data

- **Sample corpus** (`data/sample_corpus.jsonl`): written for this repo, for demos and tests.
- **Climate-FEVER** (from Day 2): 1,535 real-world climate claims with Wikipedia evidence and
  labels. Diggelmann et al., 2020. [Paper](https://arxiv.org/abs/2012.00614)

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the full 20-day plan with a "done when" check for each day.

## Limitations

- The rule-based normalizer handles English only.
- The sample corpus is tiny and only for demonstration. Real evaluation uses Climate-FEVER.
- A verdict from ClaimLens is a research output, not a final judgment on truth.
