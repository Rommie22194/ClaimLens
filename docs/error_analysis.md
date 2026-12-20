# Error analysis: why the verdict is wrong

The pipeline gets 537 of 967 test claims wrong (clean claims, tuned rule, DISPUTED left out;
macro-F1 0.438). This page asks which step causes those failures, to decide what to fix next.

Reproduce with `python -m claimlens.errors`. It writes `results/error_sample.jsonl` (the 50 sampled
failures, each with its five passages and NLI scores) and `results/error_causes.json` (the counts
below). The labels are in [`error_labels.csv`](error_labels.csv), one row per failure with a note.

## Method

1. **Sample.** 50 of the 537 failures, drawn uniformly with seed 0.
2. **Stage, by rule.** Each failure gets a stage from the data alone: was gold evidence in the top 5?
3. **Cause, by reading.** One annotator, an AI assistant (Claude), read each claim, its gold label, and the five passages with
   their scores, and gave one cause: the first step of the pipeline that went wrong.

| Cause | Meaning |
| --- | --- |
| `no_relevant_passage` | None of the five passages bears on the claim. |
| `nli_false_refute` | No passage refutes the claim, and a related passage passes the contradiction threshold (0.995). |
| `nli_false_support` | No passage supports the claim, and a topical passage passes the low entailment threshold (0.02). |
| `nli_missed_support` | A passage supports the claim, and NLI gives it entailment under the threshold. |
| `nli_missed_refute` | A passage refutes the claim, and NLI gives it contradiction under the threshold. |
| `needs_reasoning` | The answer needs numbers, several passages together, or background knowledge. |
| `questionable_gold` | The gold label is doubtful, or the claim is an opinion or too vague to check. |

## Results

**Stage, all 537 failures** (no judgment involved):

| Stage | Failures | Share |
| --- | --- | --- |
| Gold evidence in the top 5, verdict still wrong | 245 | 46% |
| Claim has gold evidence, none retrieved | 146 | 27% |
| Claim has no gold evidence (annotators found none) | 146 | 27% |

**Cause, 50 sampled failures:**

| Cause | Count | Share |
| --- | --- | --- |
| `questionable_gold` | 15 | 30% |
| `nli_false_refute` | 10 | 20% |
| `needs_reasoning` | 9 | 18% |
| `no_relevant_passage` | 8 | 16% |
| `nli_false_support` | 5 | 10% |
| `nli_missed_support` | 3 | 6% |
| `nli_missed_refute` | 0 | 0% |

With 50 failures, each share has a 95% interval of roughly ±13 points. The ranking of the top
causes is a finding; a difference of two or three counts is not.

**Cause by stage, 50 sampled failures:**

| Stage | Causes |
| --- | --- |
| Gold evidence retrieved (25) | questionable_gold 9, needs_reasoning 8, nli_false_refute 4, nli_missed_support 3, nli_false_support 1 |
| No gold evidence (15) | nli_false_refute 6, nli_false_support 4, questionable_gold 4 |
| Gold evidence not retrieved (10) | no_relevant_passage 8, needs_reasoning 1, questionable_gold 1 |

## Findings

**1. Retrieval is not the main bottleneck.** Retrieval misses explain 27% of all failures. In 46%
the gold evidence is already in the top 5 and the verdict is still wrong. This explains why the
retrieval gains from normalization on Day 9 to 11 did not move macro-F1 significantly (an
interpretation, not a tested claim).

**2. NLI says "contradiction" for passages that are merely different.** `nli_false_refute` is the
largest NLI error (10 of 50). DeBERTa gives contradiction of 0.995 or more to passages on the same
topic that do not conflict with the claim:

- *"International Energy Agency ... continue to see a role for coal"* against *"The IEA has a broad
  role in promoting alternate energy sources"*: contradiction 0.999.
- A claim about a study by Bjorn Stevens against a passage quoting the journalist William K.
  Stevens: contradiction 0.999. The shared name is enough.

**3. One stray contradiction can outvote a strong support.** The rule lets the single most
confident passage win. Over all 537 failures, 14 were predicted REFUTES although a top-5 passage
had entailment of 0.5 or more. Example: *"[South Australia] has the most expensive electricity in
the world"*. One passage says *"South Australia has the highest power prices in the world"*
(entailment 0.99). Another, on renewable energy growth, gets contradiction 0.999 and wins.

**4. Single-passage NLI cannot combine evidence.** 9 of 50 need two passages together, arithmetic,
or background knowledge. Example: *"The costs of inaction far outweigh the costs of mitigation"*
needs the Stern Review's inaction cost (5 to 20% of GDP) from one passage and the mitigation cost
(1 to 2% of GDP) from another. Each passage on its own is neutral, which is correct NLI behavior.

**5. Climate-FEVER labels are noisy.** 15 of 50 failures have a gold label that does not survive
reading the evidence. Two examples:

- Claim 2744 *"Dropped stations show more warming than kept stations"* is gold SUPPORTS. Claim 2746,
  nearly the same text, is gold NOT_ENOUGH_INFO.
- *"Discovery Of Massive Volcanic CO2 Emissions Discredits Global Warming Theory"* is gold SUPPORTS.
  It is a known myth.

So part of the gap to a perfect score cannot be closed by any system, and macro-F1 on this data
understates the pipeline. The numbers in the README are not corrected for this.

## What to fix, in order

1. **Aggregation** (finding 3). Weigh each passage by its reranker score, or let a contradiction
   win only when no passage strongly supports the claim. Cheap: it reuses the cached NLI scores
   and can be tuned on dev like the current rule.
2. **NLI calibration** (finding 2). The tuned thresholds (support 0.02, refute 0.995) already show
   that raw probabilities are badly calibrated here. A model fine-tuned on fact-checking pairs, or
   calibration on dev, would target this directly.
3. **Multi-passage premise** (finding 4). Give NLI the top passages together instead of one at a
   time, within the model's 512-token limit.

Better retrieval comes last: it addresses only 8 of the 50 sampled failures.

## Limitations

- One annotator (an AI assistant), no human check, no agreement measured. The `questionable_gold` and `needs_reasoning` labels are
  judgment calls; the stage labels are not.
- One cause per failure hides failures with two problems. Example: claim 1430 has a questionable
  gold label and is also a case of finding 3.
- The sample is 50 claims. The stage counts cover all 537 failures; the cause counts do not.
