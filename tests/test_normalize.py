from claimlens.normalize import normalize_post


def test_strips_urls_mentions_and_emojis():
    post = "@climatebot the sun is causing warming 🔥🔥 https://t.co/abc123"
    assert normalize_post(post) == "the sun is causing warming"


def test_splits_camel_case_hashtags():
    assert normalize_post("#ClimateHoax is real") == "Climate Hoax is real"


def test_expands_slang_and_squashes_repeats():
    assert normalize_post("u r sooooo wrong bc volcanoes emit more CO2") == (
        "you are soo wrong because volcanoes emit more CO2"
    )


def test_keeps_repeated_digits_in_numbers():
    assert normalize_post("over 31,000 scientists since 2000") == "over 31,000 scientists since 2000"
