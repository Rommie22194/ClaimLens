"""Health-domain transfer on real tweets. Run: python -m claimlens.covert_eval

The full pipeline (hybrid+rerank over the 717 CoVERT snippets, DeBERTa NLI, rule) runs on the 300
CoVERT tweets in three input conditions:

- raw:   the tweet as posted (mentions are already "@username" in the release)
- rule:  the tweet after the rule normalizer
- model: the rule-normalized tweet corrected by the T5 model (claimlens/rewrite.py)

Nothing is tuned on tweets. Retrieval settings and the verdict rule are the ones tuned on
Climate-FEVER dev, so this measures transfer to a new domain and to real noise at once. There is no
clean version of a tweet, so the loss from noise cannot be measured here, only the recovery.

Writes results/covert_e2e.json.
"""

import json
import random
import re
from collections import Counter
from dataclasses import replace

from claimlens.covert import COVERT_SHA256, agreement, load_covert, read_rows
from claimlens.dense import CACHE_DIR
from claimlens.e2e import LABELS, confusion, predict, score
from claimlens.evaluate import RESULTS_DIR, macro_f1, paired_bootstrap_diff
from claimlens.noise_eval import _mean_ci, _paired_mean_diff, retrieval_scores
from claimlens.normalize import normalize_post
from claimlens.retrieve import RERANK_DEPTH, RRF_K, build_retriever
from claimlens.schema import Claim, Evidence, Hit, Judgment, Verdict
from claimlens.verify import RULE, TOP_K, ZERO_SHOT_RULE, NLIVerifier

CONDITIONS = ("raw", "rule", "model")
CONTROL_SEEDS = (0, 1, 2)
COMPARISONS = (("rule", "raw"), ("model", "raw"), ("model", "rule"))


def model_rewrites(claims: list[Claim]) -> dict[str, str]:
    from claimlens.rewrite import REWRITER_REVISION, Rewriter

    path = CACHE_DIR / f"rewrites-covert-{COVERT_SHA256[:8]}-{REWRITER_REVISION[:8]}.json"
    if not path.exists():
        texts = Rewriter(keep_trailing_tags=True).rewrite_many([c.text for c in claims])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(zip((c.id for c in claims), texts)), ensure_ascii=False), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def make_conditions(claims: list[Claim], rewrites: dict[str, str]) -> dict[str, list[Claim]]:
    return {
        "raw": claims,
        "rule": [replace(c, text=normalize_post(c.text, keep_trailing_tags=True)) for c in claims],
        "model": [replace(c, text=rewrites[c.id]) for c in claims],
    }


def judge_all(conditions: dict[str, list[Claim]], corpus: list[Evidence]) -> dict[str, dict[str, list[Judgment]]]:
    """Retrieve and run NLI once per tweet and condition, cached like claimlens.e2e."""
    path = CACHE_DIR / f"judgments-covert-{COVERT_SHA256[:8]}-hybrid+rerank-rrf{RRF_K}-d{RERANK_DEPTH}-k{TOP_K}.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    missing = [name for name in conditions if name not in cache]
    if missing:
        retriever, verifier = build_retriever("hybrid+rerank", corpus), NLIVerifier()
        for name in missing:
            cache[name] = {c.id: [[j.hit.evidence.id, j.entailment, j.contradiction, j.neutral]
                                  for j in verifier.judge(c.text, retriever.search(c.text, TOP_K))]
                           for c in conditions[name]}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache), encoding="utf-8")
    return {name: {cid: [Judgment(Hit(Evidence(eid, "", ""), 0.0), e, c, n) for eid, e, c, n in row]
                   for cid, row in cache[name].items()}
            for name in conditions}


def oracle_judgments(claims: list[Claim], corpus: list[Evidence]) -> dict[str, list[Judgment]]:
    """NLI over each tweet's own gold snippets instead of retrieved ones: is retrieval or NLI the problem?

    Tweets without gold evidence get no passages, so the rule answers NOT_ENOUGH_INFO for them.
    """
    path = CACHE_DIR / f"judgments-covert-{COVERT_SHA256[:8]}-oracle.json"
    if not path.exists():
        texts, verifier = {e.id: e for e in corpus}, NLIVerifier()
        rows = {c.id: [[j.hit.evidence.id, j.entailment, j.contradiction, j.neutral]
                       for j in verifier.judge(c.text, [Hit(texts[eid], 1.0) for eid in c.evidence_ids])]
                for c in claims}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows), encoding="utf-8")
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {cid: [Judgment(Hit(Evidence(eid, "", ""), 0.0), e, c, n) for eid, e, c, n in row]
            for cid, row in rows.items()}


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
MIN_SENTENCE_WORDS = 3


def sentences(text: str) -> list[str]:
    """Split a tweet into sentences; fragments under three words ("Source:", "lol.") are dropped
    unless nothing else is left."""
    parts = [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
    kept = [s for s in parts if len(s.split()) >= MIN_SENTENCE_WORDS]
    return kept or parts or [text]


def random_pieces(text: str, seed: int) -> list[str]:
    """Control for Day 14: the same words as sentences(text), cut into the same number of pieces,
    but at random word boundaries instead of sentence ends. Seeded per tweet."""
    kept = sentences(text)
    words = " ".join(kept).split()
    k = min(len(kept), len(words))
    if k <= 1:
        return [" ".join(words)] if words else kept
    cuts = sorted(random.Random(f"{seed}:{text}").sample(range(1, len(words)), k - 1))
    bounds = [0, *cuts, len(words)]
    return [" ".join(words[a:b]) for a, b in zip(bounds, bounds[1:])]


def sentence_judgments(claims: list[Claim], passages: dict[str, list[str]], corpus: list[Evidence],
                       tag: str, split=sentences) -> dict[str, list[Judgment]]:
    """Day 14: NLI per (passage, tweet sentence) instead of (passage, whole tweet).

    Each passage keeps its highest entailment and its highest contradiction over the tweet's
    sentences, so the verdict rule is unchanged. Tests whether multi-sentence hypotheses are why
    NLI almost never finds entailment on tweets.
    """
    path = CACHE_DIR / f"judgments-covert-{COVERT_SHA256[:8]}-sentences-{tag}.json"
    if not path.exists():
        texts, verifier = {e.id: e for e in corpus}, NLIVerifier()
        rows = {}
        for c in claims:
            row = []
            for eid in passages[c.id]:
                hits = [Hit(texts[eid], 1.0)]
                per = [verifier.judge(s, hits)[0] for s in split(c.text)]
                row.append([eid, max(j.entailment for j in per), max(j.contradiction for j in per),
                            min(j.neutral for j in per)])
            rows[c.id] = row
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows), encoding="utf-8")
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {cid: [Judgment(Hit(Evidence(eid, "", ""), 0.0), e, c, n) for eid, e, c, n in row]
            for cid, row in rows.items()}


def median_max_entailment(claims: list[Claim], judgments: dict[str, list[Judgment]]) -> float:
    values = sorted(max((j.entailment for j in judgments[c.id]), default=0.0) for c in claims)
    return round(values[len(values) // 2], 4)


def unanimous(lines) -> set[str]:
    """Ids of tweets whose three annotators gave the same label."""
    rows = [json.loads(line) for line in lines if line.strip()]
    return {r["id"] for r in rows if len({e[0] for e in r["evidence"]}) == 1}


def main() -> None:
    lines = read_rows()
    claims, corpus = load_covert()
    conditions = make_conditions(claims, model_rewrites(claims))
    judgments = judge_all(conditions, corpus)

    gold = [c.label for c in claims]
    f1 = lambda g, p: macro_f1(g, p, LABELS)
    preds = {name: predict(claims, judgments[name], RULE) for name in CONDITIONS}
    zero_shot = {name: predict(claims, judgments[name], ZERO_SHOT_RULE) for name in CONDITIONS}
    retrieval = {name: retrieval_scores(claims, judgments[name]) for name in CONDITIONS}
    oracle = oracle_judgments(conditions["rule"], corpus)
    oracle_preds = predict(claims, oracle, RULE)
    rule_input = conditions["rule"]
    retrieved_ids = {cid: [j.hit.evidence.id for j in js] for cid, js in judgments["rule"].items()}
    sent_retrieved = sentence_judgments(rule_input, retrieved_ids, corpus, "retrieved")
    sent_oracle = sentence_judgments(rule_input, {c.id: list(c.evidence_ids) for c in claims}, corpus, "oracle")
    sent_preds = {"retrieved": predict(claims, sent_retrieved, RULE), "oracle": predict(claims, sent_oracle, RULE)}
    control = {}
    for seed in CONTROL_SEEDS:
        split = lambda text, seed=seed: random_pieces(text, seed)
        for name, ids, sent_pred in (("retrieved", retrieved_ids, sent_preds["retrieved"]),
                                     ("oracle", {c.id: list(c.evidence_ids) for c in claims}, sent_preds["oracle"])):
            pred = predict(claims, sentence_judgments(rule_input, ids, corpus, f"random{seed}-{name}", split), RULE)
            control.setdefault(name, []).append({
                "seed": seed, "macro_f1": round(f1(gold, pred), 4),
                "sentences_minus_random": paired_bootstrap_diff(f1, gold, sent_pred, pred),
            })
    agreed = unanimous(lines)
    keep = [i for i, c in enumerate(claims) if c.id in agreed]

    result = {
        "dataset": "CoVERT (Mohr, Wuehrl and Klinger, LREC 2022)", "tweets": len(claims),
        "tweets_for_retrieval": len(retrieval["raw"]["hit"]), "corpus_snippets": len(corpus),
        "labels": dict(Counter(c.label.value for c in claims).most_common()),
        "annotator_agreement": agreement(lines),
        "retriever": f"hybrid+rerank (rrf_k={RRF_K}, rerank_depth={RERANK_DEPTH})", "top_k": TOP_K,
        "rule": vars(RULE), "tuned_on": "Climate-FEVER dev; nothing tuned on tweets",
        "examples": [{name: conditions[name][i].text for name in CONDITIONS} for i in range(3)],
        "majority_class_supports": score(gold, [Verdict.SUPPORTS] * len(gold)),
        "conditions": {
            name: {
                "hit@5": _mean_ci(retrieval[name]["hit"]),
                "recall@5": _mean_ci(retrieval[name]["recall"]),
                "verdict_tuned_rule": score(gold, preds[name]),
                "verdict_zero_shot_rule": score(gold, zero_shot[name]),
                "verdict_tuned_rule_unanimous": score([gold[i] for i in keep], [preds[name][i] for i in keep]),
            }
            for name in CONDITIONS
        },
        "unanimous_tweets": len(keep),
        "differences": {
            f"{a}_minus_{b}": {
                "hit@5": _paired_mean_diff(retrieval[a]["hit"], retrieval[b]["hit"]),
                "recall@5": _paired_mean_diff(retrieval[a]["recall"], retrieval[b]["recall"]),
                "macro_f1": paired_bootstrap_diff(f1, gold, preds[a], preds[b]),
            }
            for a, b in COMPARISONS
        },
        "oracle_evidence_rule_input": {
            "verdict_tuned_rule": score(gold, oracle_preds),
            "verdict_zero_shot_rule": score(gold, predict(claims, oracle, ZERO_SHOT_RULE)),
            "oracle_minus_retrieved": paired_bootstrap_diff(f1, gold, oracle_preds, preds["rule"]),
        },
        "rule_input_median_max_entailment": median_max_entailment(claims, judgments["rule"]),
        "sentence_level_rule_input": {
            "prediction": "If whole-tweet hypotheses are the cause, sentence-level NLI raises the median max "
                          "entailment well above the whole-tweet value and raises oracle macro-F1 significantly.",
            "sentences_per_tweet_median": sorted(len(sentences(c.text)) for c in rule_input)[len(claims) // 2],
            "median_max_entailment": {"retrieved": median_max_entailment(claims, sent_retrieved),
                                      "oracle": median_max_entailment(claims, sent_oracle),
                                      "oracle_whole_tweet": median_max_entailment(claims, oracle)},
            "retrieved": {
                "verdict_tuned_rule": score(gold, sent_preds["retrieved"]),
                "verdict_zero_shot_rule": score(gold, predict(claims, sent_retrieved, ZERO_SHOT_RULE)),
                "minus_whole_tweet": paired_bootstrap_diff(f1, gold, sent_preds["retrieved"], preds["rule"]),
            },
            "oracle": {
                "verdict_tuned_rule": score(gold, sent_preds["oracle"]),
                "verdict_zero_shot_rule": score(gold, predict(claims, sent_oracle, ZERO_SHOT_RULE)),
                "minus_whole_tweet": paired_bootstrap_diff(f1, gold, sent_preds["oracle"], oracle_preds),
            },
            "confusion_retrieved": confusion(gold, sent_preds["retrieved"]),
            "random_split_control": {
                "prediction": "If sentence boundaries matter, sentence splits beat random splits of the same "
                              "words into the same number of pieces. If the gain only comes from more chances "
                              "to cross a threshold, random splits score about the same.",
                **control,
            },
        },
        "tuned_minus_zero_shot_raw": paired_bootstrap_diff(f1, gold, preds["raw"], zero_shot["raw"]),
        "confusion_tuned_raw": confusion(gold, preds["raw"]),
    }
    out = RESULTS_DIR / "covert_e2e.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
