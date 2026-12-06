import json
import math

import pytest
from conftest import AMY, JACK, MODEL

from voicenotes.voiceprints import Library, cosine, match, mean_vector


def test_match_above_threshold_only():
    # AC-4
    centroids = {"Jack": JACK}
    result = match({"S0": [0.9, 0.1, 0.0], "S1": [0.0, 0.0, 1.0]}, centroids, threshold=0.55)
    assert set(result) == {"S0"}
    assert result["S0"][0] == "Jack"
    assert result["S0"][1] == pytest.approx(cosine([0.9, 0.1, 0.0], JACK))


def test_threshold_is_inclusive():
    vector = [1.0, 1.0, 0.0]  # 和 JACK 的相似度約 0.7071
    similarity = cosine(vector, JACK)
    assert match({"S0": vector}, {"Jack": JACK}, threshold=similarity)["S0"][0] == "Jack"
    assert match({"S0": vector}, {"Jack": JACK}, threshold=similarity + 0.01) == {}


def test_one_person_goes_to_most_similar_speaker():
    # AC-4：兩位說話者都像 Jack，只配給相似度高的
    result = match({"S0": [0.8, 0.6, 0.0], "S1": [0.99, 0.1, 0.0]}, {"Jack": JACK}, threshold=0.5)
    assert set(result) == {"S1"}


def test_best_pairs_first_across_people():
    result = match(
        {"S0": [0.9, 0.4, 0.0], "S1": [0.2, 0.9, 0.0]},
        {"Jack": JACK, "Amy": AMY},
        threshold=0.5,
    )
    assert {s: n for s, (n, _) in result.items()} == {"S0": "Jack", "S1": "Amy"}


def test_empty_library_matches_nobody():
    assert match({"S0": JACK}, {}, threshold=0.0) == {}


def test_mean_vector_normalizes_each_sample_first():
    # 大小不同的樣本先正規化，平均不會被長度大的樣本主導
    result = mean_vector([[10.0, 0.0], [0.0, 1.0]])
    assert result == pytest.approx([math.sqrt(0.5), math.sqrt(0.5)])


def test_enroll_twice_counts_two_and_uses_mean(tmp_path):
    # AC-7
    library = Library(tmp_path)
    library.add_sample("Jack", [1.0, 0.0], MODEL)
    library.add_sample("Jack", [0.0, 2.0], MODEL)
    assert library.people() == {"Jack": 2}
    assert library.centroids(MODEL)["Jack"] == pytest.approx([math.sqrt(0.5), math.sqrt(0.5)])


def test_other_model_samples_are_ignored(tmp_path):
    # AC-4：不同聲紋模型的樣本不參與比對
    library = Library(tmp_path)
    library.add_sample("Jack", JACK, MODEL)
    library.add_sample("Amy", AMY, "old/model")
    assert set(library.centroids(MODEL)) == {"Jack"}


def test_same_output_speaker_not_enrolled_twice(tmp_path):
    library = Library(tmp_path)
    first = library.add_sample("Jack", JACK, MODEL, source_output="out/a.mp3", source_speaker="S0")
    second = library.add_sample("Jack", JACK, MODEL, source_output="out/a.mp3", source_speaker="S0")
    other = library.add_sample("Jack", JACK, MODEL, source_output="out/a.mp3", source_speaker="S1")
    assert first is not None and second is None and other is not None
    assert library.people() == {"Jack": 2}


def test_find_by_source_uses_full_path(tmp_path):
    # AC-9：只刪完整路徑相同的樣本
    library = Library(tmp_path / "vp")
    library.add_sample("Jack", JACK, MODEL, source_audio="C:/a/meeting.m4a")
    library.add_sample("Jack", JACK, MODEL, source_audio="C:/b/meeting.m4a")
    assert len(library.find("Jack")) == 2
    found = library.find("Jack", "C:/a/meeting.m4a")
    assert len(found) == 1
    library.remove(found)
    assert library.people() == {"Jack": 1}
    remaining = json.loads(library.find("Jack")[0].read_text(encoding="utf-8"))
    assert remaining["source_audio"] == "C:/b/meeting.m4a"
    library.remove(library.find("Jack"))
    assert library.people() == {}
    assert not (tmp_path / "vp" / "Jack").exists()


@pytest.mark.parametrize("bad", ["", "  ", "a/b", "a\\b", "..", "x:y"])
def test_bad_names_are_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        Library(tmp_path).add_sample(bad, JACK, MODEL)
