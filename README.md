# ClaimLens

[![tests](https://github.com/Rommie22194/ClaimLens/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Rommie22194/ClaimLens/actions/workflows/tests.yml)

**Retrieval-augmented fact-checking of social media posts, with every verdict grounded in cited evidence.**

Social media posts are short, noisy, and full of hashtags, emojis, slang, and links.
Misinformation spreads fast in this format, but most fact-checking systems are built and tested
on clean, well-written claims. ClaimLens takes a raw post, turns it into a checkable claim,
retrieves evidence, and returns a verdict (`SUPPORTS`, `REFUTES`, or `NOT_ENOUGH_INFO`) with the
evidence it used, so every answer can be traced back to a source.

> **Status:** Day 16 of 20. Setup is one command, and CI runs it and the tests on every push. A Streamlit demo runs the full pipeline (`streamlit run app.py`). The noise experiment is complete on Climate-FEVER, every number with a
> 95% CI. On 300 real COVID-19 tweets the verdict step first failed to transfer; judging each tweet
> in pieces raised macro-F1 from 0.25 to 0.35, a significant gain, with nothing tuned on tweets. A
> control showed that sentence boundaries do not matter: random cuts work as well.
> Progress is tracked day by day in [ROADMAP.md](ROADMAP.md).

## Research question

> How much does social-media noise hurt retrieval-augmented fact-checking, and how much of that
> loss does claim normalization recover?

The experiment compares four input conditions (clean claim, noisy post, rule-normalized post,
model-normalized post) across retrievers (BM25, dense, hybrid) on the Climate-FEVER benchmark.

**Answer so far (synthetic noise on Climate-FEVER, test split):** noise costs the full pipeline
0.147 hit@5 (from 0.668 to 0.521). The rule normalizer recovers 50% of that loss, and rules plus a
T5 correction model recover 63%. Typos and hashtags cause most of the loss. The verdict changes
are not significant, because the verdict step is the weak link even on clean claims. On real
COVID-19 tweets (CoVERT) normalization adds a small, significant recall@5 gain (+0.019 rules, +0.022
rules plus T5). The verdict step at first fails to transfer (macro-F1 0.25, below always answering
SUPPORTS); running NLI on pieces of the tweet instead of the whole tweet raises it to 0.35, whether
the pieces are sentences or random cuts.

Climate is the case-study domain because Climate-FEVER provides real-world claims with
annotated evidence. Nothing in the pipeline is specific to climate: a different evidence corpus
gives a fact-checker for a different domain. Day 13 tests this on real COVID-19 tweets.

| Input | BM25 Recall@5 | Dense Recall@5 | Hybrid Recall@5 | Verdict macro-F1 |
| --- | --- | --- | --- | --- |
| Clean claim | 0.305 | 0.362 | 0.448 | 0.438 |
| Noisy post | 0.217 | 0.248 | 0.331 | 0.407 |
| Rule-normalized | 0.262 | 0.257 | 0.382 | 0.432 |
| Model-normalized | 0.276 | 0.312 | 0.400 | 0.413 |

Dense is e5-small-v2. The hybrid column is hybrid retrieval with reranking, the retriever the full
pipeline uses. Every cell with its CI, and the paired differences, are in [results/ablation.md](results/ablation.md).

### Retrieval results on clean claims

All numbers are on the **held-out test split**: 743 claims with gold evidence, searching all 5,240
passages. Every setting was tuned on the separate dev split only (see [Data](#data)).

| Retriever | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR |
| --- | --- | --- | --- | --- | --- |
| BM25 | 0.108 | 0.305 | 0.394 | 0.490 | 0.373 |
| Dense: all-MiniLM-L6-v2 | 0.121 | 0.346 | 0.458 | 0.565 | 0.426 |
| Dense: e5-small-v2 | 0.126 | 0.362 | 0.465 | 0.572 | 0.411 |
| Hybrid: BM25 + e5, Reciprocal Rank Fusion | 0.147 | 0.395 | 0.523 | 0.616 | 0.459 |
| Hybrid + cross-encoder reranker | **0.149** | **0.448** | **0.585** | **0.693** | **0.492** |

How to read these numbers:

- **Recall@k** is the fraction of a claim's gold evidence found in the top k results, averaged over claims.
  **MRR** is the average of 1 / (rank of the first gold result).
- Recall@5 matters most, because the verdict step reads the top 5 passages.
- Random retrieval would score about 0.001 Recall@5.
- Recall@1 cannot exceed **0.521**, because many claims have several gold sentences and one result
  can cover only one of them.
- Most BM25 misses are vocabulary mismatch. One gold sentence says "many species" where the claim
  says "polar bears". Wikipedia writes "CO 2" (from a subscript) while claims write "CO2", so
  word-based matching fails. Dense retrieval fixes the first case but not the second.
- **BM25 and dense retrieval succeed on different claims.** Counting test claims with at least one
  gold sentence in the top 5: both succeed on 284, only BM25 on 82, only e5 on 130, neither on 247.
  Picking the better of the two per claim would reach 66.8%, against 55.7% for e5 alone.
- Hybrid retrieval fuses the two rankings with **Reciprocal Rank Fusion**: each passage scores
  1 / (k + rank) from each retriever, so BM25 and cosine scores never have to share a scale.
  k = 10 was best on dev (`results/tuning_dev.json`).
- The **cross-encoder reranker** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reads the claim and each of
  the top 50 fused passages together and reorders them. It finds gold evidence in the top 5 for
  **66.8%** of test claims, matching the per-claim oracle above, and adds 0.053 Recall@5 over the
  hybrid alone. Differences have no confidence intervals yet; those come on Day 7.

### Verdict results on clean claims

Test split, 967 claims (the 108 `DISPUTED` claims are left out, because the system answers three
labels). Brackets are 95% bootstrap confidence intervals over claims.

| System | Accuracy | Macro-F1 |
| --- | --- | --- |
| Majority class (always `SUPPORTS`) | 0.474 [0.441, 0.504] | 0.214 [0.204, 0.223] |
| Claim only: TF-IDF + logistic regression, no evidence | 0.478 [0.449, 0.510] | 0.427 [0.394, 0.461] |
| Retrieval + NLI, zero-shot rule | 0.387 [0.359, 0.418] | 0.384 [0.355, 0.413] |
| Retrieval + NLI, rule tuned on dev | 0.445 [0.416, 0.476] | **0.438** [0.406, 0.470] |

What these numbers say:

- **Macro-F1** averages the F1 of the three labels with equal weight. Accuracy alone rewards
  ignoring the rare `REFUTES` label: always answering `SUPPORTS` gets 0.474 accuracy but 0.214 macro-F1.
- **Tuning the rule on dev helps.** Paired bootstrap on test: +0.054 macro-F1 over the zero-shot
  rule, 95% CI [0.026, 0.082].
- **The evidence-based system does not yet beat the claim-only baseline.** The difference is +0.011,
  95% CI [-0.033, 0.054], so it is not significant. A model that never reads evidence, trained on
  only 414 dev claims, does as well. Claim wording alone carries much of the label, and the NLI step
  is the weak link (see below).
- The tuned rule is extreme: `SUPPORTS` if any top-5 passage has entailment above 0.02, `REFUTES`
  only if contradiction reaches 0.995. Off-the-shelf NLI probabilities are poorly calibrated on
  Climate-FEVER: Wikipedia sentences rarely strictly entail a claim, and contradiction fires on
  loosely related sentences.
- Counting `DISPUTED` as `NOT_ENOUGH_INFO` instead of leaving it out changes little: accuracy 0.451,
  macro-F1 0.436 on all 1,075 test claims.
- Retrieval is not the main bottleneck: 66.8% of test claims have gold evidence in the top 5, but
  the verdict is right for only 44.5%.

### Noise generator

The experiment needs the **same claim** with and without noise, so that any drop in results comes
from the noise alone. `claimlens/noise.py` turns a clean claim into a tweet-like post. The same
claim, seed and noise types always give the same post, and each claim gets its own random stream.

```
clean: Because you are told the government is lying, volcanoes emit more carbon dioxide than humans.
slang: ngl bc u r told the govt is lying, volcanoes emit more carbon dioxide than humans.
typo:  Because you are told the government is lynig, vooolcanoes emit more carbon dioxide than humans.
```

Five noise types can be switched on alone or together:

| Type | What it does | Word overlap with clean claim: noisy → after normalizer |
| --- | --- | --- |
| `surface` | 1 to 3 emojis, sometimes an @mention, a t.co link | 0.78 → **1.00** |
| `hashtag` | two adjacent words become `#CamelCase`; 1 or 2 topical hashtags are added | 0.77 → 0.89 |
| `slang` | "you" → "u", "because" → "bc", ...; an interjection such as "lol" or "smh" | 0.91 → 0.94 |
| `typo` | character typos in about 10% of words (at least one); sometimes a stretched vowel | 0.80 → **0.80** |
| `case` | lowercase post with one word in ALL CAPS | 1.00 → 1.00 |
| all five | | **0.50 → 0.69** |

Word overlap is the Jaccard overlap of lowercased word sets over all 1,535 claims (seed 0). It is a
text-level preview, not a retrieval result: the rule normalizer fully undoes surface noise, partly
undoes hashtags and slang, and does nothing for typos. Case noise leaves the lowercased words
unchanged but may still affect cased models. Day 9 measures what this does to retrieval and verdicts.

Building the generator exposed a normalizer bug: squashing repeated characters also hit digits, so
"31,000" became "31,00". It now squashes letters only. Reported results were not affected, because
evaluation on clean claims does not run the normalizer.

### Noise results, end to end

Test split. The same claims go through the full pipeline in four conditions: the clean claim, a
noisy post made from it (all five noise types, seed 0), that post after the rule normalizer, and
that post after the rule normalizer plus a T5 correction model (the model normalizer).
The verdict rule stays the one tuned on clean dev claims, so only the input changes. Retrieval is
scored on the 743 claims with gold evidence, verdicts on the 967 non-`DISPUTED` claims. Brackets
are 95% bootstrap CIs.

| Condition | Hit@5 | Recall@5 | Verdict accuracy | Verdict macro-F1 | Predicted S / R / NEI |
| --- | --- | --- | --- | --- | --- |
| Clean claim | 0.668 [0.633, 0.701] | 0.448 [0.421, 0.477] | 0.445 | 0.438 [0.406, 0.470] | 247 / 251 / 469 |
| Noisy post | 0.521 [0.483, 0.560] | 0.331 [0.304, 0.359] | 0.455 | 0.407 [0.376, 0.437] | 579 / 216 / 172 |
| Rule-normalized | 0.594 [0.557, 0.630] | 0.382 [0.356, 0.411] | 0.439 | 0.432 [0.400, 0.466] | 280 / 236 / 451 |
| Model-normalized | 0.614 [0.577, 0.649] | 0.400 [0.371, 0.428] | 0.421 | 0.413 [0.380, 0.443] | 258 / 277 / 432 |

Paired bootstrap differences (same claims in both conditions):

| Comparison | Hit@5 | Recall@5 | Macro-F1 |
| --- | --- | --- | --- |
| Noisy − clean | **−0.147** [−0.183, −0.116] | **−0.117** [−0.142, −0.097] | −0.031 [−0.069, 0.008] |
| Normalized − noisy | **+0.073** [+0.046, +0.101] | **+0.051** [+0.033, +0.068] | +0.025 [−0.013, +0.063] |
| Model-normalized − noisy | **+0.093** [+0.063, +0.124] | **+0.070** [+0.049, +0.091] | +0.006 [−0.026, +0.041] |
| Model-normalized − rule-normalized | +0.020 [−0.005, +0.046] | **+0.018** [+0.000, +0.037] | −0.019 [−0.052, +0.012] |
| Normalized − clean | **−0.074** [−0.104, −0.046] | **−0.066** [−0.088, −0.047] | −0.006 [−0.038, +0.028] |
| Model-normalized − clean | **−0.054** [−0.077, −0.032] | **−0.048** [−0.066, −0.032] | −0.025 [−0.051, +0.002] |

Bold differences are significant (the interval excludes 0).

What these numbers say:

- **Noise hurts retrieval clearly.** Hit@5 drops from 0.668 to 0.521: for one claim in seven, no
  gold passage reaches the five passages NLI reads.
- **The rule normalizer recovers about half of the retrieval loss** (0.073 of 0.147 hit@5, 0.051 of
  0.117 recall@5). The rest is likely typos and added words (topical hashtags, interjections),
  which the normalizer could not undo at this point. Day 11 measures each noise type on its own to test this.
- **The model normalizer recovers more, but only a little more.** It recovers 0.093 of the 0.147
  hit@5 loss (63%), against 0.073 (50%) for the rule normalizer alone. Over the rule normalizer the
  gain is +0.020 hit@5 (not significant) and +0.018 recall@5 (just significant). On text it looked
  much better (see below), so word overlap overstates the benefit for retrieval. The ablation
  below shows why: the gain depends strongly on the retriever.
- **Neither normalizer brings the verdict back significantly**, and the model normalizer's verdict
  macro-F1 is slightly (not significantly) below the rule normalizer's.
- **The verdict drop is not significant**, because the verdict step is already weak on clean claims
  (it does not beat the claim-only baseline). A weak verdict step hides part of the retrieval loss.
- **Accuracy goes up under noise, and it is misleading.** Noisy posts push the NLI model toward
  entailment, so the tuned rule (support threshold 0.02) answers `SUPPORTS` 579 times instead of 247.
  `SUPPORTS` is the majority label, so accuracy rises while macro-F1 falls. Normalizing the post
  brings the label mix back to the clean one.

### Ablation: which noise hurts, and which retriever

[results/ablation.md](results/ablation.md) has the full tables: recall@5 and hit@5 for four input
conditions by four retrievers, paired differences, and recall@5 for each noise type alone. Test
split, 743 claims with gold evidence. Main findings, all from paired bootstrap intervals:

**Noise type** (recall@5 loss when only that noise is added, then what the rule normalizer recovers):

| Noise type | BM25 | e5 | Hybrid + rerank | Rules recover it? |
| --- | --- | --- | --- | --- |
| typo | **−0.038** | **−0.052** | **−0.059** | no (≈ 0 for every retriever) |
| hashtag | **−0.034** | **−0.062** | **−0.037** | about half to three quarters |
| surface | **−0.011** | **−0.018** | **−0.017** | fully |
| slang | −0.001 | −0.007 | −0.005 | nothing to recover |
| case | 0.000 | 0.000 | 0.000 | nothing to recover |

- **Typos and hashtags cause most of the loss.** For the full pipeline, typos alone cost 0.059
  recall@5, half of the 0.117 lost to all noise. The per-type losses add up to roughly the combined
  loss, so the noise types mostly act independently.
- **Rules cannot fix typos; the model normalizer can.** On typo-only noise it adds +0.035 recall@5
  over rules for the full pipeline (+0.022 BM25, +0.025 e5, all significant), recovering about half
  (e5) to 60% (BM25, full pipeline) of the typo loss.
- **Case and slang noise do nothing here.** All the retrievers lowercase their input, so case noise
  is invisible to them. Slang costs nothing significant.

**Retriever** (all noise types together):

- **The dense retriever is the most fragile and gains most from the model normalizer.** Noise costs
  e5 0.114 recall@5 against 0.088 for BM25. Rules alone do not help e5 significantly (+0.009,
  CI [−0.009, +0.026]), but the model normalizer does (+0.055 over rules, significant). For BM25 the
  model adds only +0.014 over rules (not significant).
- This refutes the guess made on Day 10 that dense retrieval tolerates typos and that the model
  normalizer would mostly help BM25. It was the reverse. A likely reason (not tested): a subword
  encoder splits a misspelled word into unusual pieces, and the T5 correction restores the word.
- Why rules help e5 on hashtag-only and surface-only noise but not on all noise together is not
  explained yet. A guess: the leftover words rules cannot remove (topical hashtags such as
  "Climate Hoax", interjections such as "lol") shift a dense query embedding more than a BM25 query.
- **The reranker loses the most to noise (−0.117) and also recovers the most** with either
  normalizer, so the full pipeline still ranks best in every condition.

### Model normalizer

The rule normalizer cannot fix typos. The model normalizer runs the rule normalizer first, then a
small seq2seq correction model: `vennify/t5-base-grammar-correction` (T5-base fine-tuned on the
JFLEG grammar-correction corpus, pinned revision, license CC BY-NC-SA 4.0, non-commercial). No LLM
is used anywhere in the pipeline.

The model was chosen on 100 noisy dev posts by word overlap with the clean claim
(`results/rewriter_selection_dev.json`):

| Normalizer | Word overlap with clean claim |
| --- | --- |
| Rule only | 0.703 |
| Rule + `google/flan-t5-small` | 0.687 |
| Rule + `google/flan-t5-base` | 0.708 |
| Rule + `vennify/t5-base-grammar-correction` | **0.847** |

Flan-T5, prompted to fix spelling and remove hashtags and slang, mostly copied its input back. A
"rewrite as one sentence" prompt sometimes dropped facts (it deleted "over the last 14 years"). The
correction model fixes typos without rewriting the claim:

```
noisy:      @user5009 bruh pluto's climate change ❄️ 👀 🙄 over #TheLast 14 yeasr is liiikely a seasonal event. #climate https://t.co/...
rule:       bruh pluto's climate change over The Last 14 yeasr is liikely a seasonal event. climate
rule + T5:  bruh Pluto's climate change over the last 14 years is lilikely a seasonal event.
```

It does not undo everything (the stretched "liiikely" became "lilikely"), and it sometimes swaps a
word for a common one ("climatologists" became "scientists" in one dev example), which can hurt
retrieval.

### Error analysis

Why is the verdict wrong? 50 of the 537 test failures, sampled with a fixed seed, each labeled
with the first step that went wrong ([docs/error_analysis.md](docs/error_analysis.md)):

| Cause | Share of 50 |
| --- | --- |
| Gold label doubtful, or claim too vague to check | 30% |
| NLI gives "contradiction" to a passage that is only different | 20% |
| Needs several passages, numbers, or background knowledge | 18% |
| No relevant passage retrieved | 16% |
| NLI passes a merely topical passage as support | 10% |
| NLI misses a supporting passage | 6% |

- Over all 537 failures, gold evidence was in the top 5 for 46%; retrieval missed it for 27%.
  **The verdict step is the bottleneck, not retrieval.**
- The rule lets the most confident passage win, so one stray contradiction can outvote a strong
  support: 14 failures were predicted REFUTES although a passage had entailment of 0.5 or more.
- About a third of the sampled failures have a gold label that does not survive reading the
  evidence, so macro-F1 on Climate-FEVER understates the pipeline.

### Real COVID-19 tweets (health-domain transfer)

The full pipeline on the 300 CoVERT tweets, searching the 717 pooled evidence snippets. **Nothing is
tuned on tweets**: retrieval settings and the verdict rule come from Climate-FEVER dev
(`results/covert_e2e.json`). Brackets are 95% bootstrap CIs.

| Input | Hit@5 | Recall@5 | Verdict macro-F1 |
| --- | --- | --- | --- |
| Raw tweet | 0.421 [0.369, 0.479] | 0.237 [0.202, 0.276] | 0.248 [0.197, 0.298] |
| Rule-normalized | 0.445 [0.393, 0.500] | 0.256 [0.220, 0.296] | 0.245 [0.197, 0.297] |
| Model-normalized | 0.445 [0.393, 0.503] | 0.260 [0.223, 0.299] | 0.247 [0.196, 0.297] |
| Always `SUPPORTS` | | | 0.265 (accuracy 0.660) |
| Gold evidence given to NLI (oracle) | | | 0.236 [0.181, 0.285] |

- **Normalization helps retrieval on real tweets, but less than on synthetic noise.** Recall@5 rises
  by 0.019 with rules and 0.022 with rules plus T5, both significant (paired bootstrap); hit@5 gains
  are not significant. The T5 step adds nothing over rules here (+0.003). Why is not measured; a
  guess is that these tweets have fewer typos than the synthetic posts.
- **The verdict step does not transfer.** Macro-F1 is 0.25 in every condition, below always answering
  `SUPPORTS`. The pipeline answers `NOT_ENOUGH_INFO` for 205 of 300 tweets.
- **NLI is the bottleneck, not retrieval.** Given each tweet's own gold evidence instead of retrieved
  passages, macro-F1 is 0.236, no better (difference −0.009, not significant). The median of the
  highest entailment among a tweet's five passages is 0.003. A likely reason (not yet tested): the
  hypothesis is the whole tweet, several sentences of claim, opinion and sarcasm, while the NLI model
  was trained on single-sentence pairs. This matches the Climate-FEVER error analysis.
- Hit@5 understates retrieval here: gold evidence is only the snippets annotators found for that
  tweet, and many tweets share a topic (vaccines, masks), so a relevant snippet from another tweet
  counts as a miss.
- On the 172 tweets where all three annotators agree, macro-F1 is about the same (0.22 to 0.23).

**Day 14: judging each sentence of the tweet.** To test the explanation above, the tweet is split
into sentences (fragments under three words dropped; median 2 sentences per tweet), NLI judges every
passage against every sentence, and each passage keeps its highest entailment and contradiction.
Retrieval and the rule are unchanged, and nothing is tuned on tweets. The prediction, written
before the run: if whole-tweet hypotheses are the cause, oracle macro-F1 rises significantly.

| Rule-normalized tweet, tuned rule | Whole tweet | Sentence by sentence | Difference (paired, 95% CI) |
| --- | --- | --- | --- |
| Retrieved passages | 0.245 | **0.353** [0.298, 0.404] | +0.108 [0.053, 0.161] |
| Gold evidence (oracle) | 0.236 | **0.373** [0.316, 0.426] | +0.137 [0.085, 0.191] |

- **The prediction held.** Both gains are significant, and the full pipeline now beats always
  answering `SUPPORTS` (0.265 lies below its CI). It answers `NOT_ENOUGH_INFO` for 115 tweets, not 205.
- Median best entailment rises from 0.003 to 0.022, still low. Taking the maximum over several
  pieces also gives each passage more chances to cross a threshold, so a control was run.

**Control: random cuts instead of sentences.** The same words are cut into the same number of
pieces at random word boundaries (3 seeds). Prediction, written before the run: if sentence
boundaries matter, sentence splits beat random splits.

| Passages | Sentence split | Random split, seeds 0 / 1 / 2 | Sentence minus random |
| --- | --- | --- | --- |
| Retrieved | 0.353 | 0.351 / 0.366 / 0.350 | +0.002, −0.013, +0.003 (none significant) |
| Gold evidence (oracle) | 0.373 | 0.375 / 0.368 / 0.400 | −0.002, +0.005, −0.027 (none significant) |

- **The sentence-boundary explanation is refuted.** Random cuts score the same as sentence cuts.
  The gain is real (+0.108 over the whole tweet), but it comes from judging shorter pieces and taking
  the maximum, not from respecting sentences.
- Two explanations remain and are not separated: NLI handles shorter hypotheses better, or the
  maximum over several pieces simply crosses the thresholds more often. A tweet-level calibration of
  the thresholds, or one piece per tweet of matched length, would tell them apart.
- The verdict is still far from Climate-FEVER (0.438): `REFUTES` is predicted 70 times but right 22 times.

### Off-topic posts

NLI models are trained on related sentence pairs, and this one calls unrelated pairs contradictions:
"my cat learned to open the fridge today" was `REFUTES` with a score of 0.999. A filter now stops a
passage from voting when the reranker scores it under -5. The threshold was tuned on Climate-FEVER dev
for macro-F1 and keeps 98% of the retrieved gold passages there. No off-topic post was used to tune it.

To measure it, posts were checked against the wrong corpus, where `NOT_ENOUGH_INFO` is the only right
answer. False verdicts are all other answers.

| Off-topic posts | False verdicts before | After | Difference [95% CI] |
| --- | --- | --- | --- |
| 300 COVID-19 tweets on the climate corpus | 20.0% | 2.0% | -18.0 points [-22.3, -14.0] |
| 1,075 climate claims on the COVID-19 corpus | 21.6% | 0.7% | -20.9 points [-23.4, -18.5] |

What the filter does to on-topic posts (verdict macro-F1):

| Test set | Before | After | Difference [95% CI] |
| --- | --- | --- | --- |
| Climate-FEVER, clean | 0.438 | 0.448 | +0.010 [0.003, 0.018], significant |
| Climate-FEVER, noisy | 0.407 | 0.418 | +0.011 [-0.021, 0.042] |
| Climate-FEVER, rule normalizer | 0.432 | 0.441 | +0.010 [-0.008, 0.026] |
| Climate-FEVER, rule + T5 | 0.413 | 0.426 | +0.013 [0.001, 0.024], significant |
| CoVERT tweets, rule normalizer | 0.245 | 0.237 | -0.008 [-0.019, 0.003] |

- No on-topic set gets significantly worse, but all three CoVERT conditions drop slightly (-0.001 to -0.015).
- These off-topic posts come from a different domain, which is the easy case. A climate post whose
  exact claim is missing from the corpus is harder, and this test does not cover it.
- The demo and `check` use the filter. The other result tables in this README were measured without it.

Full numbers: [results/offtopic.json](results/offtopic.json).

### Trailing hashtags

"... mass bleaching from marine heatwaves #ClimateCrisis" used to become "... marine heatwaves Climate
Crisis". The extra words are not part of the claim, and entailment fell from 0.999 to 0.002. The
normalizer now drops hashtags after the end of a post. It keeps them if the word before is a linking
word ("get vaccinated against #COVID19") or if the post has nothing else.

Three treatments were compared on 414 noisy dev claims, with the selection rule fixed in advance: the
best mean macro-F1 over hashtag-only and all noise, and the simpler option if the two ways of dropping
do not differ significantly.

| Treatment (dev) | Mean macro-F1 |
| --- | --- |
| Keep the words (before) | 0.423 |
| **Drop before retrieval and NLI (chosen)** | 0.445 |
| Drop for NLI only, retrieve with them | 0.448 |

Verdict macro-F1 on the test split and on real tweets, with the off-topic filter on:

| Test set | Keep | Drop | Difference [95% CI] |
| --- | --- | --- | --- |
| Climate-FEVER noisy posts, rules | 0.441 | 0.470 | +0.029 [0.000, 0.057], just significant |
| Climate-FEVER noisy posts, rules + T5 | 0.426 | 0.442 | +0.016 [-0.002, 0.036] |
| CoVERT tweets, rules | 0.237 | 0.242 | +0.005 [-0.007, 0.022] |
| CoVERT tweets, rules + T5 | 0.245 | 0.248 | +0.003 [0.000, 0.009] |

- **The gain is in the verdict, not retrieval.** Hit@5 and recall@5 do not change significantly on any
  test set. The hit@5 gain seen on dev (+0.037 and +0.051) did not hold on test.
- **The synthetic result is the favorable case.** The noise generator adds topic tags to every post.
  Only 28 of the 300 real tweets end in hashtags that are dropped, so little can change there. In all
  28, the removed tags were topics and not part of a sentence (checked by hand).
- The demo, `search` and `check` drop trailing hashtags. The earlier result tables kept them.

Full numbers: [dev](results/hashtags_dev.json), [test](results/hashtags_test.json).

## How it works

```
 social media post
        |
        v
 [1] Normalize      remove URLs, @mentions, emojis; split #CamelCaseHashtags; expand slang;
                    drop topic hashtags after the end of the post
        |
        v
 [2] Retrieve       BM25 + dense embeddings, fused by rank, then a cross-encoder reranks the top 50
        |
        v
 [3] Verify         DeBERTa NLI judges each of the top 5 sentences; a rule outputs the verdict with citations
        |
        v
 verdict + evidence IDs
```

| Module | Purpose |
| --- | --- |
| `claimlens/schema.py` | Core data types: `Claim`, `Evidence`, `Hit`, `Verdict` |
| `claimlens/normalize.py` | Rule-based cleanup of noisy social media text |
| `claimlens/retrieve.py` | Corpus loading, BM25 retrieval, hybrid fusion (RRF), and retriever selection |
| `claimlens/dense.py` | Dense retrieval with sentence embeddings, cached in `data/cache/` |
| `claimlens/rerank.py` | Cross-encoder reranking of the top retrieved passages; marks off-topic ones |
| `claimlens/hashtags.py` | Chooses on dev how to treat trailing hashtags, then tests the choice |
| `claimlens/offtopic.py` | Tunes the off-topic filter on dev and measures false verdicts on posts from another domain |
| `claimlens/data.py` | Pinned Climate-FEVER download with checksum, parsing, evidence corpus, dev/test split, statistics |
| `claimlens/verify.py` | NLI verdict step: per-passage entail / contradict / neutral, combined into a verdict with citations |
| `claimlens/evaluate.py` | Retrieval metrics (Recall@k, MRR) and the evaluation command |
| `claimlens/tune.py` | Tunes hybrid and reranker settings on the dev split |
| `claimlens/noise.py` | Seeded noise generator: turns a clean claim into a tweet-like post, by noise type |
| `claimlens/rewrite.py` | Model normalizer: rule normalizer, then a T5 correction model; compares candidates on dev |
| `claimlens/ablation.py` | Ablation: input condition x retriever and noise type x normalizer, with paired CIs; writes `results/ablation.md` |
| `claimlens/noise_eval.py` | Noise experiment end to end: clean vs noisy vs rule-normalized, with paired bootstrap differences |
| `claimlens/errors.py` | Error analysis: samples 50 test failures, assigns each a stage, counts the hand-labeled causes |
| `claimlens/covert.py` | Pinned CoVERT download (COVID-19 tweets) with checksum, parsing, snippet corpus, statistics |
| `claimlens/covert_eval.py` | Health-domain transfer: the pipeline on CoVERT tweets (raw, rule, model), with an oracle-evidence check |
| `claimlens/e2e.py` | End-to-end verdict evaluation: tunes the rule on dev, reports test results with baselines and CIs |
| `claimlens/__main__.py` | Command-line interface |
| `app.py` | Streamlit demo |
| `bootstrap.py` | One-command setup |
| `data/sample_corpus.jsonl` | 12 short climate facts for a quick demo without downloads |

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Rommie22194/ClaimLens.git
cd ClaimLens
python bootstrap.py
```

This creates `.venv`, installs the requirements, and checks one sample post to prove the install
works. It took 5 minutes on a Windows laptop with the models already downloaded; the first run also
downloads about 800 MB of models. Skip the check with `--no-check`.

The commands below expect the environment to be active:

```bash
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

## Usage

### Web demo

```bash
streamlit run app.py
```

Paste a post and see the normalized claim, the verdict, and the five passages the verifier read,
with the cited ones marked. The sidebar picks the corpus (12 sample facts, Climate-FEVER, or
CoVERT) and the normalizer (rules, rules + T5, or none). It runs the same `check` function as the
command line. The first check downloads the models. The demo needs about 2 GB of free memory, or about
3.5 GB with the T5 option; with less, Python can crash while loading a model.

The "Trailing hashtag" and "Off topic" examples got wrong verdicts until two fixes made with the
help of this demo (see [Trailing hashtags](#trailing-hashtags) and [Off-topic posts](#off-topic-posts)).

### Command line

Retrieve evidence for a noisy post:

```bash
python -m claimlens search "lol volcanoes emit WAY more CO2 than humans 🌋 #ClimateScam https://t.co/x" -k 2
```

Output:

```
Query: lol volcanoes emit WAY more CO2 than humans

[1] ev006 (7.11) Volcanoes and CO2
    Volcanoes emit roughly 0.3 to 0.4 billion tonnes of carbon dioxide per year, less than one percent of the emissions produced by human activity.

[2] ev007 (2.08) Scientific consensus
    Multiple studies of peer-reviewed climate research find that over 97 percent of publishing climate scientists agree that recent warming is caused by humans.
```

Options:

| Flag | Meaning |
| --- | --- |
| `-k N` | Number of evidence passages to return (default 3) |
| `--corpus PATH` | Use your own corpus (JSON Lines with `id`, `title`, `text`) |
| `--raw` | Search with the post as-is, without normalization (useful for comparison) |
| `--retriever NAME` | `bm25` (default), `e5-small-v2`, `minilm`, `hybrid`, or `hybrid+rerank` |

Check a post: retrieve evidence, judge it with an NLI model, and return a verdict with citations:

```bash
python -m claimlens check "the great barrier reef had mass bleaching from marine heatwaves 😢"
```

Output (passage text shortened):

```
Claim:   the great barrier reef had mass bleaching from marine heatwaves
Verdict: SUPPORTS

Evidence read (E = entails, C = contradicts, N = neutral):
 * ev009  E 1.00  C 0.00  N 0.00
     Marine heatwaves caused mass coral bleaching on the Great Barrier Reef in 2016, 2017, ...
   ev003  E 0.00  C 0.01  N 0.99
   ...

* = cited as the reason for the verdict
```

`check` uses `hybrid+rerank` by default and accepts the same `--corpus`, `--raw`, `--retriever` and
`-k` flags as `search`.

### How the verdict is decided

`cross-encoder/nli-deberta-v3-small`, used as released with no fine-tuning, reads each of the top 5
passages (premise) against the claim (hypothesis) and outputs probabilities for entailment,
contradiction and neutral. The label order is read from the model config, not assumed.

A rule turns these into one verdict. Only the first `top_m` passages vote, and only those
the reranker scores at -5 or higher (see [Off-topic posts](#off-topic-posts)). A passage supports the
claim if its entailment reaches the support threshold, and refutes it if its contradiction reaches
the refute threshold. If neither happens, the verdict is `NOT_ENOUGH_INFO`; if both do, the more
confident label wins. Passages above the winning threshold are cited.

The three settings were tuned for macro-F1 on dev over 576 combinations
(`results/verdict_tuning_dev.json`): support 0.02, refute 0.995, top_m 5. Zero-shot defaults
(0.5, 0.5, 5) reach 0.335 dev macro-F1; the tuned rule reaches 0.452.

Findings along the way:

- **The premise is the sentence alone.** Retrieval prepends the article title, but doing the same
  for NLI turned the correct volcano contradiction (0.87) into neutral (0.02).
- **Zero-shot NLI over-predicts `REFUTES`.** With the 0.5 thresholds it answered `REFUTES` for 488 of
  967 test claims, though only 177 are refuted.
- **The tuned rule trades obvious cases for average performance.** On the sample corpus, the volcano
  post's strongest contradiction is 0.99, just under 0.995, so the tuned rule answers
  `NOT_ENOUGH_INFO` where the zero-shot rule correctly answered `REFUTES`.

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

### Generate noisy posts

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

### Run the noise experiment

```bash
python -m claimlens.noise_eval
```

Runs the full pipeline on the test split as clean claims, noisy posts, rule-normalized posts and
model-normalized posts
(about 10 minutes on CPU per new condition, then cached) and writes `results/e2e_noisy.json`.

### Run the ablation

```bash
python -m claimlens.ablation
```

Retrieves for 15 input conditions with 4 retrievers on the test split (cached after the first run)
and writes `results/ablation.json` and `results/ablation.md`.

### Evaluate verdicts end to end

```bash
python -m claimlens.e2e
```

This retrieves and judges every dev and test claim once (about 10 minutes on CPU, then cached),
tunes the rule on dev, and writes `results/e2e_clean_test.json` and `results/verdict_tuning_dev.json`.

### Error analysis

```bash
python -m claimlens.errors
```

Uses the cached judgments from `claimlens.e2e`. Writes `results/error_sample.jsonl` and
`results/error_causes.json`; the causes come from `docs/error_labels.csv`.

### Load the COVID-19 tweets

```bash
python -m claimlens.covert
```

Downloads CoVERT, checks its SHA-256, and writes `results/covert_stats.json`. The server omits an
intermediate TLS certificate, so Python may refuse the download; the error message then gives a
`curl` command that works, and the checksum is verified either way.

### Run on real COVID-19 tweets

```bash
python -m claimlens.covert_eval
```

Runs the pipeline on the 300 CoVERT tweets in three input conditions (about 5 minutes on CPU, then
cached) and writes `results/covert_e2e.json`.

### Compare trailing-hashtag treatments

```bash
python -m claimlens.hashtags --split dev
python -m claimlens.hashtags --split test
```

Writes `results/hashtags_dev.json` (about 17 minutes on CPU) and `results/hashtags_test.json` (about 40).

### Measure the off-topic filter

```bash
python -m claimlens.offtopic
```

Writes `results/offtopic.json`. The first run takes about 40 minutes on CPU, then it is cached.

## Running tests

```bash
python -m pytest -q
```

The tests also use the T5 correction model (about 890 MB download). GitHub Actions runs `bootstrap.py` and
then the tests on Ubuntu with Python 3.10 and 3.12 (`.github/workflows/tests.yml`).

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

- **CoVERT** (used on Day 13): 300 real COVID-19 tweets about biomedical claims, each with three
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

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the full 20-day plan with a "done when" check for each day.

## Limitations

- The rule-based normalizer handles English only.
- The off-topic filter needs reranker scores, so it only works with the default `hybrid+rerank`
  retriever. About 2% of off-topic COVID-19 tweets still get a verdict.
- The trailing-hashtag rule uses a fixed list of linking words, so it can still cut a hashtag that
  belongs to the sentence ("scientists study #CoralReefs").
- The sample corpus is tiny and only for demonstration. Real evaluation uses Climate-FEVER.
- The Climate-FEVER corpus contains only the 5,240 candidate sentences, not all of Wikipedia.
  Retrieval is easier in this closed setting than it would be on the open web.
- CoVERT has 300 tweets, so its confidence intervals are wide, and 66% of its labels are SUPPORTS.
- A verdict from ClaimLens is a research output, not a final judgment on truth.
