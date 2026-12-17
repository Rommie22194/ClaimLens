import json

from claimlens.errors import CAUSES, LABELS_PATH, failures, read_labels, sample, stage
from claimlens.evaluate import RESULTS_DIR
from claimlens.schema import Claim, Verdict


def test_stage_separates_retrieval_from_verdict():
    with_gold = Claim("1", "x", Verdict.SUPPORTS, ("a", "b"))
    assert stage(with_gold, ["c", "a"]) == "verdict_miss"
    assert stage(with_gold, ["c", "d"]) == "retrieval_miss"
    assert stage(Claim("2", "x", Verdict.NOT_ENOUGH_INFO), ["a"]) == "no_gold_evidence"


def test_failures_keep_only_wrong_predictions():
    claims = [Claim("1", "x", Verdict.SUPPORTS), Claim("2", "y", Verdict.REFUTES)]
    wrong = failures(claims, [Verdict.SUPPORTS, Verdict.NOT_ENOUGH_INFO])
    assert [(c.id, p) for c, p in wrong] == [("2", Verdict.NOT_ENOUGH_INFO)]


def test_sample_is_seeded_and_keeps_order():
    rows = list(range(100))
    picked = sample(rows, n=10, seed=0)
    assert picked == sample(rows, n=10, seed=0)
    assert picked == sorted(picked) and len(picked) == 10
    assert sample(rows[:3], n=10) == [0, 1, 2]


def test_every_sampled_failure_has_one_known_cause():
    with open(RESULTS_DIR / "error_sample.jsonl", encoding="utf-8") as f:
        ids = [json.loads(line)["id"] for line in f]
    labels = read_labels(LABELS_PATH)
    assert len(ids) == 50
    assert set(labels) == set(ids)
    assert set(labels.values()) <= set(CAUSES)
