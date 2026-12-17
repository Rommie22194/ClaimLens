from claimlens.noise_eval import make_conditions, retrieval_scores
from claimlens.schema import Claim, Evidence, Hit, Judgment, Verdict

CLAIMS = [
    Claim("1", "Because you are told volcanoes emit more carbon dioxide than humans.", Verdict.REFUTES, ("a", "b")),
    Claim("2", "Sea levels are rising.", Verdict.SUPPORTS, ()),
]


def _read(*ids):
    return [Judgment(Hit(Evidence(i, "", ""), 0.0), 0.0, 0.0, 1.0) for i in ids]


def test_conditions_share_ids_labels_and_gold_and_normalized_comes_from_noisy():
    conditions = make_conditions(CLAIMS)
    for name, claims in conditions.items():
        assert [(c.id, c.label, c.evidence_ids) for c in claims] == [(c.id, c.label, c.evidence_ids) for c in CLAIMS]
    assert conditions["clean"] == CLAIMS
    assert all(n.text != c.text for n, c in zip(conditions["noisy"], CLAIMS))
    assert "https://" not in conditions["normalized"][0].text


def test_retrieval_scores_skip_claims_without_gold():
    scores = retrieval_scores(CLAIMS, {"1": _read("x", "a", "y"), "2": _read("z")})
    assert scores == {"hit": [1.0], "recall": [0.5]}
