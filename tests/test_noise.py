import pytest

from claimlens.noise import NOISE_TYPES, add_noise, noisy_claims
from claimlens.normalize import normalize_post
from claimlens.schema import Claim, Verdict

CLAIM = "Because you are told the government is lying, volcanoes emit more carbon dioxide than humans."


def test_same_seed_same_post_and_different_seed_different_post():
    assert add_noise(CLAIM, 7) == add_noise(CLAIM, 7)
    assert add_noise(CLAIM, 7) != add_noise(CLAIM, 8)


@pytest.mark.parametrize("noise_type", NOISE_TYPES)
def test_every_type_changes_the_text(noise_type):
    assert add_noise(CLAIM, 1, [noise_type]) != CLAIM


def test_normalizer_fully_undoes_surface_noise():
    for seed in range(20):
        assert normalize_post(add_noise(CLAIM, seed, ["surface"])) == CLAIM


def test_normalizer_undoes_slang_but_not_interjections():
    noisy = add_noise(CLAIM, 2, ["slang"])
    assert "bc u r" in noisy and "govt" in noisy
    restored = normalize_post(noisy)
    assert "because you are told the government" in restored
    assert restored != CLAIM


def test_typos_keep_most_words_intact():
    noisy = add_noise(CLAIM, 3, ["typo"])
    same = sum(a == b for a, b in zip(CLAIM.split(), noisy.split()))
    assert 0 < len(CLAIM.split()) - same <= 5


def test_hashtag_noise_joins_two_words_and_adds_topic_tags():
    noisy = add_noise(CLAIM, 4, ["hashtag"])
    tags = [t for t in noisy.split() if t.startswith("#")]
    assert len(tags) >= 2


def test_unknown_type_is_rejected():
    with pytest.raises(ValueError):
        add_noise(CLAIM, 0, ["sarcasm"])


def test_noisy_claims_keep_id_label_and_gold_and_differ_per_claim():
    claims = [Claim("1", CLAIM, Verdict.REFUTES, ("ev:1",)), Claim("2", CLAIM, Verdict.REFUTES, ("ev:1",))]
    noisy = noisy_claims(claims, seed=0)
    assert [(c.id, c.label, c.evidence_ids) for c in noisy] == [(c.id, c.label, c.evidence_ids) for c in claims]
    assert noisy[0].text != noisy[1].text
    assert noisy == noisy_claims(claims, seed=0)
