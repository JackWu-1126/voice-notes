from conftest import words

from voicenotes.align import assign_speakers, cues, paragraphs
from voicenotes.types import Turn, Word


def speakers(result):
    return [w.speaker for w in result]


def test_word_goes_to_speaker_with_most_overlap():
    # AC-2：0.9–1.5 和 A 重疊 0.1 秒、和 B 重疊 0.5 秒
    turns = [Turn(0.0, 1.0, "A"), Turn(1.0, 3.0, "B")]
    assert speakers(assign_speakers(words((0.9, 1.5, "x")), turns)) == ["B"]
    assert speakers(assign_speakers(words((0.2, 1.1, "y")), turns)) == ["A"]


def test_word_without_overlap_goes_to_nearest_speaker():
    # AC-2：落在兩段之間的空白
    turns = [Turn(0.0, 1.0, "A"), Turn(5.0, 6.0, "B")]
    assert speakers(assign_speakers(words((1.5, 1.8, "near A")), turns)) == ["A"]
    assert speakers(assign_speakers(words((4.0, 4.6, "near B")), turns)) == ["B"]
    assert speakers(assign_speakers(words((9.0, 9.5, "after")), turns)) == ["B"]


def test_no_turns_leaves_speaker_empty():
    assert speakers(assign_speakers(words((0.0, 1.0, "x")), [])) == [None]


def w(start, end, text, speaker):
    return Word(start, end, text, speaker)


def test_same_speaker_merges_and_speaker_change_splits():
    # AC-3
    result = paragraphs([w(0, 1, "今天", "A"), w(1, 2, " roadmap", "A"), w(2, 3, "好", "B"), w(3, 4, "的", "B")])
    assert [(p.speaker, p.text) for p in result] == [("A", "今天 roadmap"), ("B", "好的")]
    assert (result[0].start, result[0].end) == (0, 2)


def test_pause_longer_than_three_seconds_splits():
    # AC-3：停頓剛好 3 秒不分段，超過才分段
    exactly = paragraphs([w(0, 1, "一", "A"), w(4.0, 5, "二", "A")])
    longer = paragraphs([w(0, 1, "一", "A"), w(4.1, 5, "二", "A")])
    assert [p.text for p in exactly] == ["一二"]
    assert [p.text for p in longer] == ["一", "二"]


def test_blank_words_are_skipped():
    assert paragraphs([w(0, 1, " ", "A")]) == []


def test_cues_split_long_speech():
    # AC-6：同一人連續說話，字幕每條不超過 7 秒或 40 個字
    long_time = [w(i, i + 1, "字", "A") for i in range(20)]
    for cue in cues(long_time):
        assert cue.end - cue.start <= 7
    long_text = [w(i * 0.1, i * 0.1 + 0.1, "字", "A") for i in range(50)]
    texts = [c.text for c in cues(long_text)]
    assert len(texts) == 2
    assert all(len(t) <= 40 for t in texts)
