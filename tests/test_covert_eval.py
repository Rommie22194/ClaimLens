import json

from claimlens.covert_eval import CONDITIONS, make_conditions, random_pieces, sentences, unanimous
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


def test_sentences_split_on_end_marks_and_drop_short_fragments():
    text = "Masks reduce spread of the virus. Source: Vaccines cause no clotting at all! lol."
    assert sentences(text) == ["Masks reduce spread of the virus.", "Source: Vaccines cause no clotting at all!"]
    assert sentences("Wow. Ok.") == ["Wow.", "Ok."]
    assert sentences("one claim without an end mark") == ["one claim without an end mark"]


def test_random_pieces_keep_the_words_and_the_number_of_pieces():
    text = "Masks reduce spread of the virus. Source: Vaccines cause no clotting at all! lol."
    pieces = random_pieces(text, seed=0)
    assert len(pieces) == len(sentences(text))
    assert " ".join(pieces).split() == " ".join(sentences(text)).split()
    assert pieces == random_pieces(text, seed=0)
    assert random_pieces("Just one sentence here.", seed=0) == ["Just one sentence here."]
