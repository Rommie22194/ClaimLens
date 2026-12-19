"""Off-topic posts and the relevance filter. Run: python -m claimlens.offtopic

NLI gives unrelated passages high contradiction scores, so a post about anything could get REFUTES.
The filter stops passages that the reranker scores under MIN_RELEVANCE from voting.

1. Tune the threshold on Climate-FEVER dev for macro-F1, with the verdict rule held fixed. No
   off-topic post is used for tuning.
2. Measure false verdicts on posts checked against the wrong corpus, where NOT_ENOUGH_INFO is the
   only right answer: CoVERT tweets against Climate-FEVER, and Climate-FEVER test claims against CoVERT.
3. Measure what the filter costs on the normal test sets.

Writes results/offtopic.json.
"""

import json
from dataclasses import replace
from functools import partial

from claimlens import covert_eval, e2e, noise_eval
from claimlens.covert import load_covert
from claimlens.data import load_climate_fever, select_split
from claimlens.dense import CACHE_DIR
from claimlens.e2e import LABELS, predict, score, scored
from claimlens.evaluate import RESULTS_DIR, macro_f1, paired_bootstrap_diff
from claimlens.noise import noisy_claims
from claimlens.normalize import normalize_post
from claimlens.rerank import MIN_RELEVANCE, Reranker
from claimlens.retrieve import build_retriever
from claimlens.schema import Claim, Evidence, Hit, Judgment, Verdict
from claimlens.verify import RULE, TOP_K, NLIVerifier

THRESHOLDS = (-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3)


def mark_relevance(judgments: dict[str, list[Judgment]], scores: dict, threshold: float) -> dict[str, list[Judgment]]:
    """The same judgments with passages under the threshold marked off topic. Scores: {claim id: {passage id: score}}."""
    return {cid: [replace(j, hit=replace(j.hit, relevant=scores[cid][j.hit.evidence.id] >= threshold)) for j in js]
            for cid, js in judgments.items()}


def relevance_scores(reranker: Reranker, posts: list[Claim], judgments: dict, corpus: dict[str, Evidence]) -> dict:
    """Reranker score of every judged passage: {claim id: {passage id: score}}."""
    pairs = [(c, j.hit.evidence.id) for c in posts for j in judgments[c.id]]
    scores: dict = {c.id: {} for c in posts}
    for (c, eid), s in zip(pairs, reranker.score([(c.text, corpus[eid]) for c, eid in pairs])):
        scores[c.id][eid] = s
    return scores


def false_verdict_rate(verdicts: list[Verdict]) -> dict:
    """Share of off-topic posts that get any verdict other than NOT_ENOUGH_INFO."""
    wrong = [float(v is not Verdict.NOT_ENOUGH_INFO) for v in verdicts]
    return noise_eval._mean_ci(wrong) | {"predicted": {v.value: verdicts.count(v) for v in LABELS}}


def cross_judgments(name: str, claims: list[Claim], corpus: list[Evidence]) -> dict[str, list[Judgment]]:
    path = CACHE_DIR / f"judgments-offtopic-{name}.json"
    if not path.exists():
        retriever, verifier = build_retriever("hybrid+rerank", corpus), NLIVerifier()
        rows = {c.id: [[j.hit.evidence.id, j.entailment, j.contradiction, j.neutral]
                       for j in verifier.judge(c.text, retriever.search(c.text, TOP_K))] for c in claims}
        path.write_text(json.dumps(rows), encoding="utf-8")
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {cid: [Judgment(Hit(Evidence(eid, "", ""), 0.0), e, c, n) for eid, e, c, n in row]
            for cid, row in rows.items()}


def main() -> None:
    claims, climate = load_climate_fever()
    tweets, covid = load_covert()
    climate_by_id, covid_by_id = {e.id: e for e in climate}, {e.id: e for e in covid}
    reranker = Reranker(base=None)
    relevance = partial(relevance_scores, reranker)
    f1 = lambda g, p: macro_f1(g, p, LABELS)

    dev_all = select_split(claims, "dev")
    dev, dev_j = scored(dev_all), e2e.judge_all(dev_all, "dev")
    dev_scores, dev_gold = relevance(dev_all, dev_j, climate_by_id), [c.label for c in dev]
    gold_scores = [dev_scores[c.id][j.hit.evidence.id] for c in dev for j in dev_j[c.id]
                   if j.hit.evidence.id in c.evidence_ids]
    runs = [{"threshold": None, "macro_f1": round(f1(dev_gold, predict(dev, dev_j, RULE)), 4), "gold_kept": 1.0}]
    for t in THRESHOLDS:
        pred = predict(dev, mark_relevance(dev_j, dev_scores, t), RULE)
        runs.append({"threshold": t, "macro_f1": round(f1(dev_gold, pred), 4),
                     "gold_kept": round(sum(s >= t for s in gold_scores) / len(gold_scores), 4)})
    best = max(runs[1:], key=lambda r: r["macro_f1"])["threshold"]
    if best != MIN_RELEVANCE:
        print(f"Warning: dev picks {best}, but rerank.MIN_RELEVANCE is {MIN_RELEVANCE}")

    test_all = select_split(claims, "test")
    off_topic_sets = {
        "covert_tweets_on_climate": ([replace(c, text=normalize_post(c.text, keep_trailing_tags=True)) for c in tweets], climate, climate_by_id),
        "climate_claims_on_covert": (test_all, covid, covid_by_id),
    }
    off_topic = {}
    for name, (posts, corpus, by_id) in off_topic_sets.items():
        before = cross_judgments(name, posts, corpus)
        after = mark_relevance(before, relevance(posts, before, by_id), best)
        pred_before, pred_after = predict(posts, before, RULE), predict(posts, after, RULE)
        flags = [[float(v is not Verdict.NOT_ENOUGH_INFO) for v in p] for p in (pred_after, pred_before)]
        off_topic[name] = {"posts": len(posts), "no_filter": false_verdict_rate(pred_before),
                           "filter": false_verdict_rate(pred_after),
                           "difference": noise_eval._paired_mean_diff(*flags)}

    climate_conditions = noise_eval.make_conditions(
        test_all, noise_eval.model_rewrites(noisy_claims(test_all, seed=noise_eval.NOISE_SEED), "test"))
    covert_conditions = covert_eval.make_conditions(tweets, covert_eval.model_rewrites(tweets))
    covert_judgments = covert_eval.judge_all(covert_conditions, covid)
    on_topic_sets = {f"climate_test_{n}": (cs, e2e.judge_all(cs, "test", n), climate_by_id)
                     for n, cs in climate_conditions.items()}
    on_topic_sets |= {f"covert_{n}": (cs, covert_judgments[n], covid_by_id) for n, cs in covert_conditions.items()}
    on_topic = {}
    for name, (posts, before, by_id) in on_topic_sets.items():
        kept = scored(posts)
        gold = [c.label for c in kept]
        after = mark_relevance(before, relevance(posts, before, by_id), best)
        pred_before, pred_after = predict(kept, before, RULE), predict(kept, after, RULE)
        on_topic[name] = {"posts": len(kept), "no_filter": score(gold, pred_before), "filter": score(gold, pred_after),
                          "macro_f1_difference": paired_bootstrap_diff(f1, gold, pred_after, pred_before)}

    result = {"min_relevance": best, "tuned_on": "Climate-FEVER dev, macro-F1, verdict rule fixed; no off-topic posts",
              "rule": vars(RULE), "tuning_dev": runs, "off_topic": off_topic, "on_topic": on_topic}
    out = RESULTS_DIR / "offtopic.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
