import json

from claimlens.covert_eval import CONDITIONS, make_conditions, unanimous
from claimlens.schema import Claim, Verdict


def test_conditions_keep_ids_and_labels_and_change_only_text():
    claims = [Claim("t1", "@username Masks work!! 😷 #COVID19 https://t.co/x", Verdict.SUPPORTS, ("covert:0",))]
    conditions = make_conditions(claims, {"t1": "Masks work."})
    assert tuple(conditions) == CONDITIONS
    assert conditions["raw"][0].text == claims[0].text
    assert "https" not in conditions["rule"][0].text and "@username" not in conditions["rule"][0].text
    assert conditions["model"][0].text == "Masks work."
    for cs in conditions.values():
        assert (cs[0].id, cs[0].label, cs[0].evidence_ids) == ("t1", Verdict.SUPPORTS, ("covert:0",))


def test_unanimous_keeps_tweets_where_all_annotators_agree():
    lines = [
        json.dumps({"id": "a", "evidence": [["SUPPORTS", "", "x", 1]] * 3}),
        json.dumps({"id": "b", "evidence": [["SUPPORTS", "", "x", 1], ["REFUTES", "", "y", 2], ["SUPPORTS", "", "z", 3]]}),
    ]
    assert unanimous(lines) == {"a"}
