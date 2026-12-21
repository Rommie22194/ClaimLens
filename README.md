# ClaimLens

[![tests](https://github.com/Rommie22194/ClaimLens/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Rommie22194/ClaimLens/actions/workflows/tests.yml)

**Fact-checks social media posts against retrieved evidence, and measures how much the noise in those posts hurts.**

Most fact-checking systems are built and tested on clean, well-written claims. Real posts have
typos, hashtags, emojis, slang and links. ClaimLens takes a raw post, cleans it into a claim, retrieves
evidence, and answers `SUPPORTS`, `REFUTES` or `NOT_ENOUGH_INFO` with the passages it relied on.

![The demo: a post with typos, an emoji and a hashtag is typed in, cleaned into a claim, and judged REFUTES with the cited passage](docs/images/demo.gif)

*The web demo on the 12-fact sample corpus, with the T5 option on. The cited passage says sea level has
risen about 20 cm since 1900. The verdict is often wrong on harder posts; see [Limitations](#limitations).*

## Research question

> How much does social-media noise hurt retrieval-augmented fact-checking, and how much of that loss
> does claim normalization recover?

**Short answer.** On Climate-FEVER, synthetic noise cuts the share of claims with gold evidence in the
top 5 from 66.8% to 52.1%. Simple cleaning rules recover half of that loss, and rules plus a T5
correction model recover 63%. The verdict step is the weak link: it is often wrong even when the right
evidence is found.

## Results

### Noise and normalization

Climate-FEVER test split. Hit@5 is the share of claims with gold evidence in the top 5 passages (743
claims). Macro-F1 scores the verdict (967 claims). Brackets are 95% bootstrap confidence intervals.

| Input | Hit@5 | Noise loss recovered | Verdict macro-F1 |
| --- | --- | --- | --- |
| Clean claim | 0.668 [0.633, 0.701] | | 0.438 [0.406, 0.470] |
| Noisy post | 0.521 [0.483, 0.560] | | 0.407 [0.376, 0.437] |
| Noisy post + rules | 0.594 [0.557, 0.630] | 50% | 0.432 [0.400, 0.466] |
| Noisy post + rules + T5 | 0.614 [0.577, 0.649] | 63% | 0.413 [0.380, 0.443] |

- The noise loss and both recoveries in hit@5 are significant. T5 over rules alone is not.
- None of the macro-F1 differences between these inputs is significant.
- Typos and hashtags cause most of the loss. Rules cannot fix typos; T5 recovers about 60% of that part.

### Main findings

1. **The verdict step is the bottleneck, not retrieval.** With the best setup on clean claims, macro-F1
   is 0.438. A classifier that never sees evidence gets 0.427, which is not significantly different.
   In 46% of the wrong verdicts, gold evidence was in the top 5.
2. **The verdict step did not transfer to real tweets at first.** On 300 COVID-19 tweets (CoVERT), with
   nothing tuned on tweets, macro-F1 is 0.245. Always answering `SUPPORTS` gets 0.265.
3. **Judging a tweet in pieces helps.** Running NLI on each sentence raises macro-F1 to 0.353
   (+0.108 [0.053, 0.161]). A control then showed that random cuts work as well, so the gain does not
   come from sentence boundaries. This is an experiment and is not part of the demo.
4. **Using the demo exposed two failures, now fixed.** Off-topic posts got a verdict about 20% of the
   time; a relevance filter cuts that to 2.0% and 0.7% on two test sets. Trailing hashtags were judged
   as part of the claim; dropping them raises macro-F1 on noisy posts from 0.441 to 0.470 (just
   significant), with no significant change on real tweets.

The table and findings 1 to 3 were measured before the two fixes in finding 4.
The [4-page report](docs/report.pdf) tells the whole story,
[docs/results.md](docs/results.md) has every table, interval and negative result, and
[docs/error_analysis.md](docs/error_analysis.md) looks at 50 wrong verdicts one by one.

## How it works

```mermaid
flowchart LR
    post["Post"] --> norm["<b>1. Normalize</b>"]
    norm --> ret["<b>2. Retrieve</b>"]
    corpus[("Evidence<br/>corpus")] --> ret
    ret -- "top 5" --> ver["<b>3. Verify</b>"]
    ver --> out["Verdict +<br/>citations"]
```

1. **Normalize.** Rules remove links, mentions, emojis and trailing hashtags, and expand slang. Optionally,
   a T5 model then fixes typos.
2. **Retrieve.** BM25 matches words and `e5-small-v2` matches meaning. Reciprocal Rank Fusion merges the
   two rankings, then a cross-encoder reranks the top 50 and marks off-topic passages.
3. **Verify.** DeBERTa NLI scores whether each of the top 5 passages entails or contradicts the claim.
   Thresholds tuned on dev turn the scores into one verdict; off-topic passages are not counted.

Every model is small enough to run on a laptop CPU, and no large language model is involved. Nothing
is specific to climate: a different evidence corpus gives a fact-checker for another topic.

## Quick start

Needs Python 3.10 or newer, about 2 GB of free memory, and about 800 MB of model downloads.

```bash
git clone https://github.com/Rommie22194/ClaimLens.git
cd ClaimLens
python bootstrap.py
```

`bootstrap.py` creates `.venv`, installs the requirements, and checks one sample post to prove the
install works. Then activate the environment and start the demo:

```bash
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

streamlit run app.py
```

The sidebar picks the evidence corpus (12 sample facts, Climate-FEVER or CoVERT) and the normalizer.
The T5 option needs about 3.5 GB of free memory and another 890 MB download. Datasets
download on first use. If the CoVERT download is refused (its server has a certificate problem), the
error message gives a `curl` command that works.

An off-topic post gets no verdict, and the demo shows why each passage was ignored:

![The demo: a post about a cat gets NOT_ENOUGH_INFO, and the climate passages are marked off topic](docs/images/demo-off-topic.png)

## Command line

```bash
python -m claimlens check "the great barrier reef had mass bleaching from marine heatwaves 😢 #ClimateCrisis"
```

```
Claim:   the great barrier reef had mass bleaching from marine heatwaves
Verdict: SUPPORTS

Evidence read (E = entails, C = contradicts, N = neutral):
 * ev009  E 1.00  C 0.00  N 0.00
     Marine heatwaves caused mass coral bleaching on the Great Barrier Reef in 2016, 2017, 2020, 2022 and 2024.
   ev003  E 0.00  C 0.01  N 0.99  (off topic, not counted)
   ...

* = cited as the reason for the verdict
```

`python -m claimlens search "<post>"` only retrieves evidence. Both commands accept:

| Flag | Meaning |
| --- | --- |
| `--corpus PATH` | Your own evidence, as JSON Lines with `id`, `title` and `text` |
| `--raw` | Use the post as it is, without normalization |
| `--retriever NAME` | `bm25`, `e5-small-v2`, `minilm`, `hybrid` or `hybrid+rerank` |
| `-k N` | Number of passages |
| `--model-normalize` | `check` only: also correct the post with T5 |

## Limitations

- **Verdicts are often wrong.** Accuracy is below 50% on Climate-FEVER. Treat a verdict as a research
  output and read the evidence.
- The main noise is synthetic. Real tweets confirm the retrieval gain from normalization, but a smaller
  one (recall@5 +0.019 with rules).
- CoVERT has only 300 tweets, so its intervals are wide, and 66% of its labels are `SUPPORTS`.
- The evidence corpora are closed sets, which makes retrieval easier than on the open web.
- About a third of 50 sampled errors have a doubtful gold label or a claim too vague to check.
- English only. The trailing-hashtag rule can still cut a hashtag that belongs to the sentence. The
  off-topic filter only works with the default `hybrid+rerank` retriever, and it was tested on posts
  from another domain, which is the easy case.

## Repository

| Path | What it holds |
| --- | --- |
| `app.py`, `bootstrap.py` | Demo and one-command setup |
| `claimlens/normalize.py`, `rewrite.py` | Rule normalizer and T5 normalizer |
| `claimlens/retrieve.py`, `dense.py`, `rerank.py` | BM25 and fusion, embeddings, reranker with the off-topic filter |
| `claimlens/verify.py` | NLI verifier, verdict rule and the full `check` pipeline |
| `claimlens/data.py`, `covert.py` | Pinned dataset downloads with checksums |
| `claimlens/noise.py` | Seeded noise generator |
| `claimlens/evaluate.py`, `e2e.py`, `tune.py` | Metrics, bootstrap intervals, tuning on dev |
| `claimlens/noise_eval.py`, `ablation.py`, `covert_eval.py`, `offtopic.py`, `hashtags.py`, `errors.py` | One script per experiment |
| `results/` | Output of every experiment, as JSON |
| `LICENSE` | MIT License for the code |
| `docs/` | [Report](docs/report.pdf), [detailed results](docs/results.md), [how to reproduce them](docs/reproduce.md), [error analysis](docs/error_analysis.md) |

Run the tests with `python -m pytest -q` (downloads the T5 model too). CI runs the setup script and the
tests on Python 3.10 and 3.12 for every push.

The project was built in 20 planned days, and [ROADMAP.md](ROADMAP.md) shows what each day had to deliver.

## Data and models

- **Climate-FEVER**: 1,535 real-world climate claims and 5,240 Wikipedia sentences, split once into 30%
  dev for tuning and 70% test. Diggelmann et al., 2020. [Paper](https://arxiv.org/abs/2012.00614)
- **CoVERT**: 300 COVID-19 tweets with crowdsourced verdicts and evidence. Mohr, Wührl and Klinger, LREC
  2022. [Paper](https://aclanthology.org/2022.lrec-1.26). Downloaded on demand, never committed.
- **Models**, all used without fine-tuning: `intfloat/e5-small-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`,
  `cross-encoder/nli-deberta-v3-small`, and `vennify/t5-base-grammar-correction` (CC BY-NC-SA 4.0,
  non-commercial use only).

Dataset statistics and pinned versions are in [docs/reproduce.md](docs/reproduce.md#data).

## License

The code is under the [MIT License](LICENSE). The datasets and models keep their own licenses, listed
above, and `docs/report/acl.sty` and `acl_natbib.bst` come from
[acl-org/acl-style-files](https://github.com/acl-org/acl-style-files).
