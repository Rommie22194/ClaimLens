import pytest

from claimlens.rewrite import Rewriter


@pytest.fixture(scope="module")
def rewriter():
    return Rewriter()


def test_fixes_typos_the_rule_normalizer_leaves(rewriter):
    post = "@user5009 bruh pluto's climate change ❄️ over #TheLast 14 yeasr is a seasonal event. https://t.co/x"
    out = rewriter(post).lower()
    assert "14 years" in out
    assert "#" not in out and "http" not in out and "@" not in out


def test_keeps_a_clean_claim_meaning(rewriter):
    out = rewriter("Volcanoes emit more carbon dioxide than humans.").lower()
    for word in ("volcanoes", "carbon dioxide", "humans"):
        assert word in out
