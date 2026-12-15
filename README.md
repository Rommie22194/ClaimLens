# ClaimLens

**Retrieval-augmented fact-checking of social media posts, with every verdict grounded in cited evidence.**

Social media posts are short, noisy, and full of hashtags, emojis, slang, and links.
Misinformation spreads fast in this format, but most fact-checking systems are built and tested
on clean, well-written claims. ClaimLens takes a raw post, turns it into a checkable claim,
retrieves evidence, and returns a verdict (`SUPPORTS`, `REFUTES`, or `NOT_ENOUGH_INFO`) with the
evidence it used, so every answer can be traced back to a source.

> **Status:** Day 4 of 20. Post normalization, BM25 and dense retrieval, the Climate-FEVER data
> pipeline, and retrieval evaluation work today.
> Progress is tracked day by day in [ROADMAP.md](ROADMAP.md).

## Research question

> How much does social-media noise hurt retrieval-augmented fact-checking, and how much of that
> loss does claim normalization recover?

The experiment compares four input conditions (clean claim, noisy post, rule-normalized post,
LLM-normalized post) across three retrievers (BM25, dense, hybrid) on the Climate-FEVER
benchmark. Results will appear in the table below as the project progresses.

| Input | BM25 Recall@5 | Dense Recall@5 | Hybrid Recall@5 | Verdict macro-F1 |
| --- | --- | --- | --- | --- |
| Clean claim | 0.306 | 0.358 | Day 5 | Day 7 |
| Noisy post | Day 9 | Day 9 | Day 9 | Day 9 |
| Rule-normalized | Day 11 | Day 11 | Day 11 | Day 11 |
| LLM-normalized | Day 11 | Day 11 | Day 11 | Day 11 |

### Retrieval results on clean claims

Evaluated on the 1,061 Climate-FEVER claims that have gold evidence, searching all 5,240 passages.

| Retriever | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR |
| --- | --- | --- | --- | --- | --- |
| BM25 | 0.110 | 0.306 | 0.396 | 0.494 | 0.376 |
| Dense: all-MiniLM-L6-v2 | 0.121 | 0.342 | 0.461 | 0.567 | 0.422 |
| Dense: e5-small-v2 | **0.127** | **0.358** | **0.464** | **0.571** | 0.418 |

How to read these numbers:

- **Recall@k** is the fraction of a claim's gold evidence found in the top k results, averaged over claims.
  **MRR** is the average of 1 / (rank of the first gold result).
- Random retrieval would score about 0.001 Recall@5.
- Recall@1 cannot exceed **0.521**, because many claims have several gold sentences and one result
  can cover only one of them.
- At least one gold sentence is in the top 5 for **50.2%** of claims.
- Most misses are vocabulary mismatch. One gold sentence says "many species" where the claim says
  "polar bears". Wikipedia writes "CO 2" (from a subscript) while claims write "CO2", so
  word-based matching fails.
- Dense retrieval fixes much of the first problem. For "Global warming is driving polar bears toward
  extinction", e5 finds the gold sentence about habitat destruction, which BM25 misses.
  The "CO2" case is still missed.
- **BM25 and dense retrieval succeed on different claims.** Counting claims with at least one gold
  sentence in the top 5: both succeed on 417, only BM25 on 116, only e5 on 183, neither on 345.
  Picking the better retriever per claim would reach 0.675, against 0.566 for e5 alone. This gap is
  the motivation for hybrid retrieval (Day 5).

## How it works

```
 social media post
        |
        v
 [1] Normalize      remove URLs, @mentions, emojis; split #CamelCaseHashtags; expand slang
        |
        v
 [2] Retrieve       BM25 or dense embeddings (now)  ->  hybrid + reranker (Day 5)
        |
        v
 [3] Verify         DeBERTa NLI judges each evidence sentence; a rule outputs the verdict with citations (Day 6)
        |
        v
 verdict + evidence IDs
```

| Module | Purpose |
| --- | --- |
| `claimlens/schema.py` | Core data types: `Claim`, `Evidence`, `Hit`, `Verdict` |
| `claimlens/normalize.py` | Rule-based cleanup of noisy social media text |
| `claimlens/retrieve.py` | Corpus loading, BM25 retrieval, and retriever selection |
| `claimlens/dense.py` | Dense retrieval with sentence embeddings, cached in `data/cache/` |
| `claimlens/data.py` | Climate-FEVER download, parsing, evidence corpus, and statistics |
| `claimlens/evaluate.py` | Retrieval metrics (Recall@k, MRR) and the evaluation command |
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
| `--retriever NAME` | `bm25` (default), `e5-small-v2`, or `minilm` |

### Use the real Climate-FEVER corpus

Download the dataset (3 MB, saved to `data/raw/`) and build the evidence corpus:

```bash
python -m claimlens.data prepare
python -m claimlens search "volcanoes emit more CO2 than humans 🌋 #ClimateScam" --corpus data/raw/climate-fever-corpus.jsonl
```

Output (top result):

```
[1] Carbon dioxide:185 (15.66) Carbon dioxide
    Human activities emit about 29 billion tons of carbon dioxide per year, while volcanoes emit between 0.2 and 0.3 billion tons.
```

Print dataset statistics:

```bash
python -m claimlens.data stats
```

### Evaluate retrieval

```bash
python -m claimlens.evaluate --retriever bm25
python -m claimlens.evaluate --retriever e5-small-v2
python -m claimlens.evaluate --retriever minilm
```

Each run writes `results/retrieval_<retriever>.json`. BM25 takes about 15 seconds. A dense model
downloads once from Hugging Face and needs about 1.5 minutes on CPU to embed the corpus the first
time. Later runs reuse the cached embeddings and finish in about 30 seconds.

## Running tests

```bash
python -m pytest -q
```

## Data

- **Sample corpus** (`data/sample_corpus.jsonl`): written for this repo, for demos and tests.
- **Climate-FEVER**: real-world climate claims, each with 5 candidate Wikipedia sentences labeled
  by annotators. Diggelmann et al., 2020. [Paper](https://arxiv.org/abs/2012.00614) /
  [Source](https://github.com/tdiggelm/climate-fever-dataset)

| Statistic | Value |
| --- | --- |
| Claims | 1,535 |
| Claim labels | SUPPORTS 654, NOT_ENOUGH_INFO 474, REFUTES 253, DISPUTED 154 |
| Claims with gold evidence | 1,061 (used for retrieval evaluation) |
| Evidence corpus | 5,240 unique sentences from 1,344 Wikipedia articles |
| Median length | 19 words per claim, 25 words per evidence sentence |

A sentence counts as **gold evidence** for a claim when annotators labeled it SUPPORTS or REFUTES.

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the full 20-day plan with a "done when" check for each day.

## Limitations

- The rule-based normalizer handles English only.
- The sample corpus is tiny and only for demonstration. Real evaluation uses Climate-FEVER.
- The Climate-FEVER corpus contains only the 5,240 candidate sentences, not all of Wikipedia.
  Retrieval is easier in this closed setting than it would be on the open web.
- A verdict from ClaimLens is a research output, not a final judgment on truth.
