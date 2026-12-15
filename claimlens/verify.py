from claimlens.normalize import normalize_post
from claimlens.schema import CheckResult, Hit, Judgment, Verdict

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
THRESHOLD = 0.5
TOP_K = 5


def decide(judgments: list[Judgment], threshold: float = THRESHOLD) -> tuple[Verdict, tuple]:
    """Combine per-passage NLI scores into one verdict and the passages that justify it.

    The strongest entailment and the strongest contradiction compete. If neither reaches the
    threshold, no passage settles the claim and the verdict is NOT_ENOUGH_INFO.
    """
    support = max((j.entailment for j in judgments), default=0.0)
    refute = max((j.contradiction for j in judgments), default=0.0)
    if max(support, refute) < threshold:
        return Verdict.NOT_ENOUGH_INFO, ()
    if support >= refute:
        verdict, strength = Verdict.SUPPORTS, lambda j: j.entailment
    else:
        verdict, strength = Verdict.REFUTES, lambda j: j.contradiction
    cited = sorted((j for j in judgments if strength(j) >= threshold), key=strength, reverse=True)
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


def check(post: str, retriever, verifier: NLIVerifier, k: int = TOP_K, normalize: bool = True,
          threshold: float = THRESHOLD) -> CheckResult:
    query = normalize_post(post) if normalize else post
    judgments = verifier.judge(query, retriever.search(query, k))
    verdict, citations = decide(judgments, threshold)
    return CheckResult(query, verdict, citations, tuple(judgments))
