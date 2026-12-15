from pathlib import Path

import pytest

from claimlens.retrieve import BM25Retriever, load_corpus
from claimlens.schema import Evidence, Hit, Judgment, Verdict
from claimlens.verify import NLIVerifier, check, decide

CORPUS = load_corpus(Path(__file__).resolve().parent.parent / "data" / "sample_corpus.jsonl")


def _j(eid, entail, contra):
    return Judgment(Hit(Evidence(eid, "t", "x"), 1.0), entail, contra, 1 - entail - contra)


def test_no_confident_passage_means_not_enough_info():
    assert decide([_j("a", 0.3, 0.2), _j("b", 0.1, 0.4)]) == (Verdict.NOT_ENOUGH_INFO, ())
    assert decide([]) == (Verdict.NOT_ENOUGH_INFO, ())


def test_strongest_signal_wins_and_only_confident_passages_are_cited():
    verdict, cited = decide([_j("a", 0.6, 0.1), _j("b", 0.0, 0.9), _j("c", 0.1, 0.7), _j("d", 0.0, 0.3)])
    assert verdict is Verdict.REFUTES
    assert [e.id for e in cited] == ["b", "c"]


@pytest.fixture(scope="module")
def verifier():
    return NLIVerifier()


@pytest.mark.parametrize("post, verdict, cited_id", [
    ("lol volcanoes emit WAY more CO2 than humans 🌋 #ClimateScam", Verdict.REFUTES, "ev006"),
    ("the great barrier reef had mass bleaching from marine heatwaves 😢", Verdict.SUPPORTS, "ev009"),
])
def test_check_returns_verdict_and_cites_the_right_passage(verifier, post, verdict, cited_id):
    result = check(post, BM25Retriever(CORPUS), verifier)
    assert result.verdict is verdict
    assert cited_id in {e.id for e in result.citations}


def test_off_topic_post_is_not_enough_info(verifier):
    result = check("my cat knocked over my coffee again 😂", BM25Retriever(CORPUS), verifier)
    assert result.verdict is Verdict.NOT_ENOUGH_INFO
    assert result.citations == ()
