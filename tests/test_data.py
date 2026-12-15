import json
from collections import Counter

from claimlens.data import parse_climate_fever, split_claims, stats
from claimlens.schema import Verdict


def _row(claim_id, label, evidences):
    return json.dumps({
        "claim_id": claim_id,
        "claim": f"claim {claim_id}",
        "claim_label": label,
        "evidences": [
            {"evidence_id": eid, "evidence_label": elabel, "article": eid.split(":")[0], "evidence": f"text of {eid}"}
            for eid, elabel in evidences
        ],
    })


LINES = [
    _row("0", "SUPPORTS", [("A:1", "SUPPORTS"), ("A:2", "NOT_ENOUGH_INFO")]),
    _row("1", "DISPUTED", [("A:1", "REFUTES"), ("B:7", "SUPPORTS")]),
    _row("2", "NOT_ENOUGH_INFO", [("B:7", "NOT_ENOUGH_INFO")]),
]


def test_gold_evidence_excludes_not_enough_info():
    claims, _ = parse_climate_fever(LINES)
    assert [c.evidence_ids for c in claims] == [("A:1",), ("A:1", "B:7"), ()]
    assert claims[1].label is Verdict.DISPUTED


def test_corpus_is_deduplicated_by_evidence_id():
    _, corpus = parse_climate_fever(LINES)
    assert [e.id for e in corpus] == ["A:1", "A:2", "B:7"]
    assert corpus[2].title == "B"


def _many_claims():
    labels = ["SUPPORTS"] * 40 + ["REFUTES"] * 20 + ["NOT_ENOUGH_INFO"] * 30 + ["DISPUTED"] * 10
    lines = [_row(str(i), label, [(f"A:{i}", "NOT_ENOUGH_INFO")]) for i, label in enumerate(labels)]
    return parse_climate_fever(lines)[0]


def test_split_is_reproducible_disjoint_and_stratified():
    claims = _many_claims()
    dev, test = split_claims(claims)
    dev_again, _ = split_claims(list(reversed(claims)))
    assert [c.id for c in dev] == [c.id for c in dev_again]
    assert not {c.id for c in dev} & {c.id for c in test}
    assert len(dev) + len(test) == len(claims)
    assert Counter(c.label for c in dev) == {
        Verdict.SUPPORTS: 12, Verdict.REFUTES: 6, Verdict.NOT_ENOUGH_INFO: 9, Verdict.DISPUTED: 3,
    }


def test_different_seed_gives_different_split():
    claims = _many_claims()
    assert {c.id for c in split_claims(claims, seed=1)[0]} != {c.id for c in split_claims(claims, seed=2)[0]}


def test_stats_counts_claims_and_corpus():
    s = stats(*parse_climate_fever(LINES))
    assert s["claims"] == 3
    assert s["claims_with_gold_evidence"] == 2
    assert s["corpus_passages"] == 3
    assert s["corpus_articles"] == 2
