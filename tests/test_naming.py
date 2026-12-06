from datetime import datetime

import pytest
from conftest import MODEL

from voicenotes.naming import NamingError, apply_names, parse_assignments
from voicenotes.pipeline import load_result, write_outputs
from voicenotes.render import build_result
from voicenotes.types import Diarization, Word
from voicenotes.voiceprints import Library


@pytest.fixture
def outdir(tmp_path):
    words = [
        Word(1.0, 2.0, "我是", "S0"),
        Word(2.0, 3.0, " Jack", "S0"),  # 內文提到 Jack，改名時不能被改掉
        Word(5.0, 6.0, "你好", "S1"),
    ]
    result = build_result(
        source="C:/inbox/a.mp3",
        source_name="a.mp3",
        words=words,
        duration=10,
        languages=["zh"],
        diarization=Diarization([], {"S0": [1.0, 0.0], "S1": [0.0, 1.0]}, MODEL),
        matches={"S0": ("Jack", 0.9)},
        processed_at=datetime(2026, 12, 7, 14, 30),
    )
    folder = tmp_path / "output" / "a.mp3"
    write_outputs(folder, result)
    return folder


def files(folder):
    return {
        name: (folder / name).read_text(encoding="utf-8")
        for name in ("transcript.md", "transcript.srt", "transcript.json")
    }


def test_name_unknown_speaker_and_enroll(outdir, tmp_path):
    # AC-8
    library = Library(tmp_path / "vp")
    apply_names(outdir, parse_assignments(["說話者1=小明"]), library)
    texts = files(outdir)
    for text in texts.values():
        assert "說話者 1" not in text
        assert "小明" in text
    assert "**[00:00:05] 小明**：你好" in texts["transcript.md"]
    assert "小明（手動命名）" in texts["transcript.md"]
    assert library.people() == {"小明": 1}
    # 重跑同一指令（新標籤已經是小明，用小明=小明），樣本數不變
    apply_names(outdir, parse_assignments(["小明=小明"]), library)
    assert library.people() == {"小明": 1}


def test_no_enroll_keeps_library(outdir, tmp_path):
    library = Library(tmp_path / "vp")
    apply_names(outdir, parse_assignments(["說話者 1=小明"]), library, enroll=False)
    assert "小明" in files(outdir)["transcript.md"]
    assert library.people() == {}


def test_correct_recognized_name_without_touching_content(outdir, tmp_path):
    # AC-8：Jack=小華 更正名字，內文的「Jack」不變
    library = Library(tmp_path / "vp")
    apply_names(outdir, parse_assignments(["Jack=小華"]), library)
    md = files(outdir)["transcript.md"]
    assert "**[00:00:01] 小華**：我是 Jack" in md
    assert load_result(outdir)["speakers"][0]["label"] == "小華"


@pytest.mark.parametrize(
    "assignment, message",
    [
        (["說話者9=小明"], "目前的說話者：Jack、說話者 1"),
        (["說話者1=Jack"], "另一位說話者"),
        (["說話者1"], "格式不對"),
        (["說話者1=a/b"], "不能用"),
    ],
)
def test_errors_leave_files_unchanged(outdir, tmp_path, assignment, message):
    library = Library(tmp_path / "vp")
    before = files(outdir)
    with pytest.raises(NamingError, match=message):
        apply_names(outdir, parse_assignments(assignment), library)
    assert files(outdir) == before
    assert library.people() == {}


def test_swap_names_in_one_command(outdir, tmp_path):
    apply_names(outdir, parse_assignments(["Jack=說話者 1", "說話者1=Jack"]), Library(tmp_path / "vp"), enroll=False)
    labels = {s["id"]: s["label"] for s in load_result(outdir)["speakers"]}
    assert labels == {"S0": "說話者 1", "S1": "Jack"}


def test_missing_transcript(tmp_path):
    with pytest.raises(NamingError, match="沒有 transcript.json"):
        apply_names(tmp_path, [("說話者 1", "小明")], Library(tmp_path / "vp"))
