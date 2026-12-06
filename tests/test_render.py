import re
from datetime import datetime

from conftest import MODEL

from voicenotes.pipeline import to_traditional
from voicenotes.render import NO_SPEECH, build_result, render_md, render_srt, srt_time
from voicenotes.types import Diarization, Word


def result_for(words, embeddings, matches):
    return build_result(
        source="C:/inbox/a.mp3",
        source_name="a.mp3",
        words=words,
        duration=3725.4,
        languages=["zh"],
        diarization=Diarization(turns=[], embeddings=embeddings, model=MODEL),
        matches=matches,
        processed_at=datetime(2026, 12, 7, 14, 30),
    )


def sample():
    words = [
        Word(3.2, 3.6, "今天", "S1"),
        Word(3.6, 4.0, " roadmap", "S1"),
        Word(15.0, 15.5, "好", "S0"),
        Word(3700.0, 3701.0, "嗯", "S2"),
    ]
    return result_for(
        words,
        {"S0": [1.0], "S1": [1.0], "S2": [1.0]},
        {"S1": ("Jack", 0.781)},
    )


def test_unknown_speakers_numbered_by_first_appearance():
    # AC-4：S1 認出是 Jack；S0 先於 S2 發言 → 說話者 1、說話者 2
    labels = {s["id"]: s["label"] for s in sample()["speakers"]}
    assert labels == {"S1": "Jack", "S0": "說話者 1", "S2": "說話者 2"}


def test_markdown_format():
    # AC-1
    md = render_md(sample())
    assert md.startswith("# a.mp3\n")
    assert "- 長度：01:02:05" in md
    assert "- 處理時間：2026-12-07 14:30" in md
    assert "- 說話者：Jack（已辨識，相似度 0.78）、說話者 1（未登錄）、說話者 2（未登錄）" in md
    assert "**[00:00:03] Jack**：今天 roadmap" in md
    assert "**[00:00:15] 說話者 1**：好" in md
    assert "**[01:01:40] 說話者 2**：嗯" in md
    for line in md.split("## 逐字稿", 1)[1].strip().splitlines():
        if line:
            assert re.fullmatch(r"\*\*\[\d\d:\d\d:\d\d\] [^*]+\*\*：.+", line), line


def test_no_speech():
    result = result_for([], {}, {})
    md = render_md(result)
    assert NO_SPEECH in md
    assert "- 說話者：無" in md
    assert render_srt(result) == ""


def test_srt_format_and_numbering():
    # AC-6
    srt = render_srt(sample())
    blocks = srt.strip().split("\n\n")
    assert [b.splitlines()[0] for b in blocks] == ["1", "2", "3"]
    for block in blocks:
        assert re.fullmatch(r"\d\d:\d\d:\d\d,\d{3} --> \d\d:\d\d:\d\d,\d{3}", block.splitlines()[1])
    assert blocks[0].splitlines()[1] == "00:00:03,200 --> 00:00:04,000"
    assert blocks[0].splitlines()[2] == "Jack：今天 roadmap"


def test_srt_time():
    assert srt_time(0) == "00:00:00,000"
    assert srt_time(3725.4) == "01:02:05,400"
    assert srt_time(59.9996) == "00:01:00,000"


def test_traditional_characters_only():
    # AC-5：只轉字形，不改用詞
    assert to_traditional("软件开发 meeting") == "軟件開發 meeting"
    assert to_traditional("视频") == "視頻"
    assert to_traditional("信息") == "信息"
