"""Trailing hashtags: choose how to treat them on dev, then test the choice.

Run: python -m claimlens.hashtags --split dev, then --split test

"... from marine heatwaves #ClimateCrisis" normalizes to "... from marine heatwaves Climate Crisis".
The extra words are not part of the claim, and NLI entailment collapses. Three treatments:

- keep:     split the tags into words and leave them in the claim
- drop:     remove them before retrieval and NLI
- drop_nli: retrieve with them, judge without them

Each runs on dev claims with hashtag noise only and with all noise. The choice is the highest mean
macro-F1 over the two; if drop and drop_nli do not differ significantly, the simpler one (drop) wins.

The test split compares drop, the choice, with keep on noisy Climate-FEVER test posts (rules, and
rules + T5) and on the real CoVERT tweets. The off-topic filter is on in every run.

Writes results/hashtags_dev.json and results/hashtags_test.json.
"""

import argparse
import json

from claimlens.data import load_climate_fever, select_split
from claimlens.e2e import LABELS
from claimlens.evaluate import RESULTS_DIR, macro_f1, paired_bootstrap_diff
from claimlens.noise import NOISE_TYPES, noisy_claims
from claimlens.noise_eval import NOISE_SEED, retrieval_scores
from claimlens.normalize import normalize_post
from claimlens.retrieve import build_retriever
from claimlens.verify import TOP_K, NLIVerifier, decide

TREATMENTS = ("keep", "drop", "drop_nli")
NOISES = {"hashtag_only": ("hashtag",), "all_noise": NOISE_TYPES}


def run_dev() -> None:
    claims, corpus = load_climate_fever()
    dev = [c for c in select_split(claims, "dev") if c.label in LABELS]
    gold = [c.label for c in dev]
    retriever, verifier = build_retriever("hybrid+rerank", corpus), NLIVerifier()
    f1 = lambda g, p: macro_f1(g, p, LABELS)

    noises = {}
    for noise, types in NOISES.items():
        posts = noisy_claims(dev, seed=NOISE_SEED, types=types)
        kept = [normalize_post(p.text, keep_trailing_tags=True) for p in posts]
        dropped = [normalize_post(p.text, keep_trailing_tags=False) for p in posts]
        hits_kept = [retriever.search(t, TOP_K) for t in kept]
        hits_dropped = [retriever.search(t, TOP_K) for t in dropped]
        judged = {
            "keep": [verifier.judge(t, h) for t, h in zip(kept, hits_kept)],
            "drop": [verifier.judge(t, h) for t, h in zip(dropped, hits_dropped)],
            "drop_nli": [verifier.judge(t, h) for t, h in zip(dropped, hits_kept)],
        }
        preds = {name: [decide(j)[0] for j in js] for name, js in judged.items()}
        rows = {}
        for name in TREATMENTS:
            found = retrieval_scores(dev, {c.id: j for c, j in zip(dev, judged[name])})
            rows[name] = {"macro_f1": round(f1(gold, preds[name]), 4),
                          "hit@5": round(sum(found["hit"]) / len(found["hit"]), 4),
                          "recall@5": round(sum(found["recall"]) / len(found["recall"]), 4),
                          "predicted": {v.value: preds[name].count(v) for v in LABELS}}
        noises[noise] = {
            "posts_changed_by_drop": sum(a != b for a, b in zip(kept, dropped)),
            "treatments": rows,
            "macro_f1_differences": {f"{a}_minus_{b}": paired_bootstrap_diff(f1, gold, preds[a], preds[b])
                                     for a, b in (("drop", "keep"), ("drop_nli", "keep"), ("drop", "drop_nli"))},
        }
    mean = {t: round(sum(n["treatments"][t]["macro_f1"] for n in noises.values()) / len(noises), 4) for t in TREATMENTS}
    result = {"split": "dev", "claims": len(dev), "noise_seed": NOISE_SEED, "mean_macro_f1": mean, "noises": noises}
    out = RESULTS_DIR / "hashtags_dev.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved to {out}")


def run_test() -> None:
    from claimlens import covert_eval, e2e, noise_eval
    from claimlens.covert import load_covert
    from claimlens.offtopic import mark_relevance, relevance_scores
    from claimlens.rerank import MIN_RELEVANCE, Reranker
    from claimlens.rewrite import Rewriter

    claims, climate = load_climate_fever()
    tweets, covid = load_covert()
    noisy = noisy_claims(select_split(claims, "test"), seed=NOISE_SEED)
    climate_kept = noise_eval.make_conditions(select_split(claims, "test"), noise_eval.model_rewrites(noisy, "test"))
    covert_kept = covert_eval.make_conditions(tweets, covert_eval.model_rewrites(tweets))
    t5 = Rewriter()
    drop_rule = lambda posts: [normalize_post(c.text) for c in posts]
    drop_model = lambda posts: t5.rewrite_many([c.text for c in posts])
    sets = {
        "climate_rule": (noisy, climate_kept["normalized"], e2e.judge_all(noisy, "test", "normalized"), drop_rule),
        "climate_model": (noisy, climate_kept["model_normalized"], e2e.judge_all(noisy, "test", "model_normalized"), drop_model),
    }
    covert_judgments = covert_eval.judge_all(covert_kept, covid)
    sets |= {"covert_rule": (tweets, covert_kept["rule"], covert_judgments["rule"], drop_rule),
             "covert_model": (tweets, covert_kept["model"], covert_judgments["model"], drop_model)}

    verifier, reranker = NLIVerifier(), Reranker(base=None)
    retrievers = {"climate": build_retriever("hybrid+rerank", climate), "covert": build_retriever("hybrid+rerank", covid)}
    corpora = {"climate": {e.id: e for e in climate}, "covert": {e.id: e for e in covid}}
    f1 = lambda g, p: macro_f1(g, p, LABELS)
    result = {"split": "test", "noise_seed": NOISE_SEED, "chosen_on_dev": "drop", "sets": {}}
    for name, (posts, kept, kept_j, drop) in sets.items():
        domain = name.split("_")[0]
        before = mark_relevance(kept_j, relevance_scores(reranker, kept, kept_j, corpora[domain]), MIN_RELEVANCE)
        # Only posts whose trailing tags are dropped can change; the rest keep their judgments.
        changed = [c for c in posts if normalize_post(c.text) != normalize_post(c.text, keep_trailing_tags=True)]
        after = dict(before)
        for c, text in zip(changed, drop(changed)):
            after[c.id] = verifier.judge(text, retrievers[domain].search(text, TOP_K))
        scored = [c for c in posts if c.label in LABELS]
        gold = [c.label for c in scored]
        preds = {k: [decide(j[c.id])[0] for c in scored] for k, j in (("keep", before), ("drop", after))}
        found = {"keep": retrieval_scores(posts, before), "drop": retrieval_scores(posts, after)}
        result["sets"][name] = {
            "posts": len(posts), "posts_changed_by_drop": len(changed),
            **{k: {"verdict": e2e.score(gold, preds[k]), "hit@5": noise_eval._mean_ci(found[k]["hit"]),
                   "recall@5": noise_eval._mean_ci(found[k]["recall"])} for k in preds},
            "drop_minus_keep": {
                "macro_f1": paired_bootstrap_diff(f1, gold, preds["drop"], preds["keep"]),
                "hit@5": noise_eval._paired_mean_diff(found["drop"]["hit"], found["keep"]["hit"]),
                "recall@5": noise_eval._paired_mean_diff(found["drop"]["recall"], found["keep"]["recall"])},
        }
        print(name, json.dumps(result["sets"][name]), flush=True)
    out = RESULTS_DIR / "hashtags_test.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="claimlens.hashtags")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    run_dev() if parser.parse_args().split == "dev" else run_test()


if __name__ == "__main__":
    main()
