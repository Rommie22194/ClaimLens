import json

from claimlens.covert import agreement, parse_covert, source
from claimlens.schema import Verdict

LINES = [
    json.dumps({"id": "t1", "claim": "@username masks work", "label": "SUPPORTS", "evidence": [
        ["SUPPORTS", "https://who.int/a", "Masks  reduce\nspread.", "x"],
        ["SUPPORTS", "https://cdc.gov/b", "Masks reduce spread.", "y"],
        ["NOT ENOUGH INFO", "https://example.org", float("nan"), "z"],
    ]}),
    json.dumps({"id": "t2", "claim": "5G spreads covid", "label": "REFUTES", "evidence": [
        ["REFUTES", "https://www.google.com/url?sa=t&url=https%3A%2F%2Ffactcheck.org%2Fx", "Radio waves cannot carry viruses.", "x"],
        ["NOT ENOUGH INFO", "https://example.org", "Masks reduce spread.", "y"],
        ["SUPPORTS", "https://example.org", "Some say so.", "z"],
    ]}),
]


def test_tweets_keep_their_text_and_majority_label():
    claims, _ = parse_covert(LINES)
    assert [(c.id, c.text, c.label) for c in claims] == [
        ("t1", "@username masks work", Verdict.SUPPORTS), ("t2", "5G spreads covid", Verdict.REFUTES)]


def test_corpus_deduplicates_snippets_and_skips_missing_text():
    claims, corpus = parse_covert(LINES)
    assert [e.text for e in corpus] == ["Masks reduce spread.", "Radio waves cannot carry viruses.", "Some say so."]
    assert claims[0].evidence_ids == ("covert:0",)
    # A snippet labeled NOT ENOUGH INFO for this tweet is not gold for it.
    assert claims[1].evidence_ids == ("covert:1", "covert:2")


def test_source_unwraps_google_redirects():
    assert source("https://www.google.com/url?sa=t&url=https%3A%2F%2Ffactcheck.org%2Fx") == "factcheck.org"
    assert source("https://www.cdc.gov/a") == "www.cdc.gov"
    assert source(float("nan")) == ""


def test_agreement_counts_distinct_labels():
    assert agreement(LINES) == {2: 1, 3: 1}
