# ClaimLens: 20-Day Roadmap

Start: **2026-12-14 (Day 1)**. Finish: **2027-01-02 (Day 20)**.

Rule for every day: the work ends in something you can run or measure, then you commit and push.
Each commit message starts with the day number, e.g. `day03: add Recall@k evaluation`.

## Research question

> How much does social-media noise (hashtags, emojis, slang, typos, URLs, mentions) hurt
> retrieval-augmented fact-checking, and how much of that loss does claim normalization recover?

This question is small enough for 20 days, gives a clear results table, and is easy to explain
in an interview.

## Week 1: Baseline retrieve-then-verify pipeline (Day 1 to 7)

| Day | Date | Task | Done when |
| --- | --- | --- | --- |
| 1 ✅ | Dec 14 | Project scaffold, data schema, rule-based normalizer, BM25 retriever on a sample corpus, tests | `pytest` passes and `python -m claimlens search "..."` returns evidence |
| 2 ✅ | Dec 15 | Load Climate-FEVER (1,535 real-world claims) from the authors' GitHub release, build the evidence corpus, print dataset statistics | `python -m claimlens.data stats` prints label counts |
| 3 ✅ | Dec 16 | Retrieval evaluation: Recall@k and MRR. Record BM25 baseline | `results/retrieval_bm25.json` exists |
| 4 ✅ | Dec 17 | Dense retriever (`intfloat/e5-small-v2` and `all-MiniLM-L6-v2`). Exact NumPy search instead of FAISS: 5,240 passages need no index | Dense numbers in `results/` |
| 5 ✅ | Dec 18 | Seeded dev/test split of the claims (about 30% dev for tuning, 70% held-out test for every reported number; Climate-FEVER ships no official split), and re-run the Day 3 and 4 baselines on test. Then hybrid retrieval (Reciprocal Rank Fusion) and a cross-encoder reranker, tuned on dev only | Same seed gives the same split, covered by a test. One test-set table comparing BM25, dense, hybrid, hybrid+rerank |
| 6 ✅ | Dec 19 | NLI verdict step: a pretrained DeBERTa NLI cross-encoder (`cross-encoder/nli-deberta-v3-small`, no fine-tuning) scores each retrieved sentence against the claim, and a rule combines them into SUPPORTS / REFUTES / NOT_ENOUGH_INFO with cited evidence IDs. No LLM | `python -m claimlens check "..."` prints a verdict and citations |
| 7 ✅ | Dec 20 | Tune the NLI threshold and combination rule on dev (zero-shot NLI over-predicts REFUTES: 0.30 accuracy on 60 dev claims). Then end-to-end evaluation on test: accuracy and macro-F1, each with a 95% bootstrap confidence interval, against a majority-class baseline and a claim-only TF-IDF + logistic regression baseline. Buffer day for catching up | `results/e2e_clean_test.json` exists |

## Week 2: The experiment (Day 8 to 14)

| Day | Date | Task | Done when |
| --- | --- | --- | --- |
| 8 ✅ | Dec 21 | Seeded noise generator that turns a clean claim into a tweet-like post | Same seed gives the same output, covered by a test |
| 9 ✅ | Dec 22 | Run the pipeline on noisy claims and measure the drop | `results/e2e_noisy.json` exists |
| 10 ✅ | Dec 23 | Model normalizer: a small seq2seq model corrects the rule-normalized post (no LLM). Flan-T5 and a T5 grammar corrector compared on dev; the T5 corrector won | Rewriter has its own test with a fixed example |
| 11 ✅ | Dec 24 | Ablation table: {clean, noisy, rule-normalized, model-normalized} x {BM25, dense, hybrid}, every cell with a 95% bootstrap confidence interval, so differences can be called significant or not | `results/ablation.md` |
| 12 ✅ | Dec 25 | Error analysis: label 50 failures by cause. Also choose and check the Day 13 dataset: CoVERT (300 COVID-19 tweets with text, verdicts and evidence) | `docs/error_analysis.md` |
| 13 ✅ | Dec 26 | Health-domain transfer: run the pipeline on the 300 CoVERT tweets, with the rule tuned on Climate-FEVER dev (no tuning on tweets). Tests both real noise and a second domain | Small table of results on real health posts |
| 14 ✅ | Dec 27 | Buffer, used to test the Day 13 explanation: NLI judges each sentence of a tweet instead of the whole tweet (prediction written before the run), plus a random-split control that refuted the sentence-boundary explanation | `sentence_level_rule_input` in `results/covert_e2e.json` |

## Week 3: Product and application (Day 15 to 20)

| Day | Date | Task | Done when |
| --- | --- | --- | --- |
| 15 ✅ | Dec 28 | Streamlit demo: paste a post, see the verdict, evidence, and normalized claim | `streamlit run app.py` works |
| 16 ✅ | Dec 29 | GitHub Actions CI running `pytest`, plus one-command setup | Green CI badge in README |
| 17 ✅ | Dec 30 | Final README: architecture diagram, results table, screenshots | README reads well for a stranger |
| 18 ✅ | Dec 31 | Technical report (4 pages, ACL style): motivation, method, results, limitations | `docs/report.pdf` |
| 19 ✅ | Jan 1 | Demo GIF, clean up, tag `v1.0` | Release `v1.0` on GitHub |
| 20 ✅ | Jan 2 | Application package: research statement that links this project to the NAIST Social Computing Laboratory (fake news and rumor detection, health surveillance on social media) | Statement draft and final repo link |

## If you fall behind

Cut in this order: the reranker on Day 5, then the Streamlit demo.
Never cut the dev/test split on Day 5: tuning on the reported claims would inflate every number.
Never cut Day 11 (the ablation table). It is the core result of the project.
Never cut Day 13 (real COVID-19 tweets). It shows the result holds on real posts and in the health domain.
