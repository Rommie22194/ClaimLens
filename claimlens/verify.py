from dataclasses import dataclass

from claimlens.normalize import normalize_post
from claimlens.schema import CheckResult, Hit, Judgment, Verdict

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
TOP_K = 5


@dataclass(frozen=True)
class Rule:
    """How per-passage NLI probabilities become one verdict.

    Only relevant passages among the first `top_m` retrieved vote. A passage supports the claim if its entailment
    reaches `support`, and refutes it if its contradiction reaches `refute`. Separate thresholds
    let the rule demand more confidence for REFUTES, which zero-shot NLI over-predicts.
    """

    support: float = 0.5
    refute: float = 0.5
    top_m: int = TOP_K


ZERO_SHOT_RULE = Rule()
# Tuned on dev for macro-F1 (results/verdict_tuning_dev.json). The extreme values say that NLI
# probabilities are poorly calibrated here: entailment rarely fires, contradiction fires too often.
RULE = Rule(support=0.02, refute=0.995, top_m=5)


def decide(judgments: list[Judgment], rule: Rule = RULE) -> tuple[Verdict, tuple]:
    """Combine per-passage NLI scores into one verdict and the passages that justify it.

    If no passage passes its threshold, the verdict is NOT_ENOUGH_INFO. If both labels have a
    passage above threshold, the more confident one wins. Every passage above the winning
    label's threshold is cited.
    """
    # NLI is trained on related pairs and calls unrelated ones contradictions, so relevance is checked first.
    voters = [j for j in judgments[: rule.top_m] if j.hit.relevant]
    support = max((j.entailment for j in voters), default=0.0)
    refute = max((j.contradiction for j in voters), default=0.0)
    options = []
    if support >= rule.support:
        options.append((support, Verdict.SUPPORTS, lambda j: j.entailment, rule.support))
    if refute >= rule.refute:
        options.append((refute, Verdict.REFUTES, lambda j: j.contradiction, rule.refute))
    if not options:
        return Verdict.NOT_ENOUGH_INFO, ()
    _, verdict, strength, threshold = max(options, key=lambda o: o[0])
    cited = sorted((j for j in voters if strength(j) >= threshold), key=strength, reverse=True)
    return verdict, tuple(j.hit.evidence for j in cited)


class NLIVerifier:
    def __init__(self, model: str = NLI_MODEL):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)
        # Label order differs between NLI models, so read it from the model instead of assuming it.
        self.columns = {label.lower(): i for i, label in self.model.model.config.id2label.items()}

    def judge(self, claim: str, hits: list[Hit]) -> list[Judgment]:
        if not hits:
            return []
        # Premise is the sentence alone: prefixing the article title (as retrieval does) turned a clear
        # contradiction (0.87) into neutral (0.02) on the volcano example, so the title is left out.
        pairs = [(h.evidence.text, claim) for h in hits]
        probs = self.model.predict(pairs, apply_softmax=True)
        c = self.columns
        return [Judgment(h, float(p[c["entailment"]]), float(p[c["contradiction"]]), float(p[c["neutral"]]))
                for h, p in zip(hits, probs)]


def check(post: str, retriever, verifier: NLIVerifier, k: int = TOP_K, normalize=normalize_post,
          rule: Rule = RULE) -> CheckResult:
    """`normalize` turns the post into a query: normalize_post, a Rewriter, or None for the raw post."""
    query = normalize(post) if normalize else post
    judgments = verifier.judge(query, retriever.search(query, k))
    verdict, citations = decide(judgments, rule)
    return CheckResult(query, verdict, citations, tuple(judgments))
