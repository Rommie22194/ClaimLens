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


def test_drops_topic_hashtags_after_the_end_of_a_post():
    assert normalize_post("reefs are bleaching 😢 #ClimateCrisis 🔥 #reef https://t.co/x") == "reefs are bleaching"


def test_keeps_a_final_hashtag_that_completes_the_sentence():
    assert normalize_post("get vaccinated against #COVID19") == "get vaccinated against COVID19"


def test_keeps_hashtags_when_the_post_has_nothing_else():
    assert normalize_post("#ClimateHoax #Scam") == "Climate Hoax Scam"


def test_earlier_experiments_can_keep_trailing_hashtags():
    assert normalize_post("reefs are bleaching #ClimateCrisis", keep_trailing_tags=True) == (
        "reefs are bleaching Climate Crisis"
    )
