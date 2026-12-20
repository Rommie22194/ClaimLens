# Reproduce the results

Set up the environment first (see the [README](../README.md#quick-start)) and activate it. Models and
intermediate judgments are cached, so each long run happens once. Times are for a 6-core laptop CPU.

Datasets download on first use, and their checksums are verified.

## Use the real Climate-FEVER corpus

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

## Evaluate retrieval

```bash
python -m claimlens.evaluate --retriever bm25
python -m claimlens.evaluate --retriever e5-small-v2
python -m claimlens.evaluate --retriever hybrid+rerank
```

Each run scores the held-out test split and writes `results/retrieval_<retriever>_test.json`.
Add `--split dev` to score the dev split instead. BM25 takes about 15 seconds. A dense model
downloads once from Hugging Face and needs about 1.5 minutes on CPU to embed the corpus the first
time; later runs reuse the cached embeddings. The reranker adds a few minutes on CPU.

To repeat the tuning (dev split only, about 8 minutes on CPU):

```bash
python -m claimlens.tune
```

## Generate noisy posts

```bash
python -m claimlens.noise "Volcanoes emit more CO2 than humans." --types slang typo --seed 1
python -m claimlens.noise          # five dev claims with all noise types
```

Each example prints the clean claim, the noisy post, and what the rule normalizer makes of it.

Check a post with the model normalizer, or repeat the dev comparison of normalizer models:

```bash
python -m claimlens check "omg volcanos emitt WAAAY more co2 than humans #ClimateScam" --model-normalize
python -m claimlens.rewrite
```

## Run the noise experiment

```bash
python -m claimlens.noise_eval
```

Runs the full pipeline on the test split as clean claims, noisy posts, rule-normalized posts and
model-normalized posts
(about 10 minutes on CPU per new condition, then cached) and writes `results/e2e_noisy.json`.

## Run the ablation

```bash
python -m claimlens.ablation
```

Retrieves for 15 input conditions with 4 retrievers on the test split (cached after the first run)
and writes `results/ablation.json` and `results/ablation.md`.

## Evaluate verdicts end to end

```bash
python -m claimlens.e2e
```

This retrieves and judges every dev and test claim once (about 10 minutes on CPU, then cached),
tunes the rule on dev, and writes `results/e2e_clean_test.json` and `results/verdict_tuning_dev.json`.

## Error analysis

```bash
python -m claimlens.errors
```

Uses the cached judgments from `claimlens.e2e`. Writes `results/error_sample.jsonl` and
`results/error_causes.json`; the causes come from `docs/error_labels.csv`.

## Load the COVID-19 tweets

```bash
python -m claimlens.covert
```

Downloads CoVERT, checks its SHA-256, and writes `results/covert_stats.json`. The server omits an
intermediate TLS certificate, so Python may refuse the download; the error message then gives a
`curl` command that works, and the checksum is verified either way.

## Run on real COVID-19 tweets

```bash
python -m claimlens.covert_eval
```

Runs the pipeline on the 300 CoVERT tweets in three input conditions (about 5 minutes on CPU, then
cached) and writes `results/covert_e2e.json`.

## Compare trailing-hashtag treatments

```bash
python -m claimlens.hashtags --split dev
python -m claimlens.hashtags --split test
```

Writes `results/hashtags_dev.json` (about 17 minutes on CPU) and `results/hashtags_test.json` (about 40).

## Measure the off-topic filter

```bash
python -m claimlens.offtopic
```

Writes `results/offtopic.json`. The first run takes about 40 minutes on CPU, then it is cached.

## Build the report

```bash
tectonic -X compile docs/report/report.tex --outdir docs
```

Writes `docs/report.pdf`. [Tectonic](https://tectonic-typesetting.github.io) 0.17 is a single-file LaTeX
engine that downloads the packages it needs. `acl.sty` and `acl_natbib.bst` in `docs/report/` come from
[acl-org/acl-style-files](https://github.com/acl-org/acl-style-files) at commit `d5adc82`.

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
| Dev / test split | 460 / 1,075 claims (318 / 743 with gold evidence), stratified by label, seed 13 |

A sentence counts as **gold evidence** for a claim when annotators labeled it SUPPORTS or REFUTES.

**Reproducibility.** The download is pinned to commit `03de616` of the dataset repository, and its
SHA-256 checksum is checked on every load. Climate-FEVER ships no official split, so ClaimLens
splits the claims once with a fixed seed: 30% dev for tuning, 70% test for every reported number.
Dense embeddings are cached under a key that hashes the passage text, so a changed corpus is
re-embedded.

- **CoVERT**: 300 real COVID-19 tweets about biomedical claims, each with three
  crowdsourced verdicts and evidence snippets from the web. Mohr, Wuehrl and Klinger, LREC 2022.
  [Paper](https://aclanthology.org/2022.lrec-1.26) /
  [Source](https://www.ims.uni-stuttgart.de/en/research/resources/corpora/bioclaim/).
  Annotations are CC BY-SA; the tweets are shared under Twitter's terms, so the data is downloaded,
  never committed.

| Statistic | Value |
| --- | --- |
| Tweets | 300 |
| Majority labels | SUPPORTS 198, REFUTES 66, NOT_ENOUGH_INFO 36 |
| Annotator agreement | all three agree on 172 tweets, two of three on 126, none on 2 |
| Evidence corpus | 717 distinct snippets from 215 websites (all tweets' snippets pooled) |
| Median length | 41 words per tweet, 40 words per snippet (18 snippets over 200 words) |
| Real noise | 192 tweets with @mentions, 100 with URLs, 53 with hashtags |

CoVERT was chosen because it is one of the few releases with the full tweet text: most COVID-19
tweet datasets share only tweet IDs, and
recovering the text needs paid access to the X API. Its
limits: 300 tweets give wide confidence intervals, and the labels lean toward SUPPORTS.
