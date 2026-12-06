"""測試共用的替身：不載入任何模型、不呼叫 ffmpeg。"""

from __future__ import annotations

from pathlib import Path

import pytest

from voicenotes import cli
from voicenotes.audio import AudioError
from voicenotes.types import Diarization, Transcription, Turn, Word

MODEL = "fake/embedding-model"
JACK = [1.0, 0.0, 0.0]
AMY = [0.0, 1.0, 0.0]


def words(*items):
    """words((0.0, 0.5, "今天"), ...)"""
    return [Word(start, end, text) for start, end, text in items]


def meeting() -> tuple[Transcription, Diarization]:
    """兩人對話：SPEAKER_00 像 Jack，SPEAKER_01 像 Amy。"""
    transcription = Transcription(
        words=words(
            (0.5, 1.0, "今天"),
            (1.0, 1.5, "看"),
            (1.5, 2.0, " roadmap"),
            (3.0, 3.5, "好"),
            (3.5, 4.0, "的"),
        ),
        duration=65.0,
        languages=["zh"],
    )
    diarization = Diarization(
        turns=[Turn(0.0, 2.2, "SPEAKER_00"), Turn(2.8, 4.5, "SPEAKER_01")],
        embeddings={"SPEAKER_00": [0.9, 0.1, 0.0], "SPEAKER_01": [0.1, 0.95, 0.0]},
        model=MODEL,
    )
    return transcription, diarization


class FakeEngine:
    def __init__(self, transcription=None, diarization=None):
        default_t, default_d = meeting()
        self.transcription = transcription or default_t
        self.diarization = diarization or default_d
        self.calls: list[tuple] = []
        self.wavs: list[Path] = []

    def transcribe(self, wav_path, language):
        assert wav_path.is_file(), "轉寫時暫存 WAV 應該存在"
        self.wavs.append(wav_path)
        self.calls.append(("transcribe", language))
        return self.transcription

    def diarize(self, wav_path, num_speakers):
        assert wav_path.is_file()
        self.wavs.append(wav_path)
        self.calls.append(("diarize", num_speakers))
        return self.diarization


def fake_convert(src: Path, dst: Path) -> None:
    if b"BROKEN" in src.read_bytes():
        raise AudioError("ffmpeg 讀不了這個檔案：Invalid data found")
    dst.write_bytes(b"RIFF fake wav")


@pytest.fixture
def engine(monkeypatch):
    fake = FakeEngine()
    monkeypatch.setattr(cli, "make_engine", lambda model, online: fake)
    monkeypatch.setattr(cli, "to_wav", fake_convert)
    return fake


@pytest.fixture
def dirs(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    return {
        "inbox": inbox,
        "output": tmp_path / "output",
        "voiceprints": tmp_path / "voiceprints",
        "env": tmp_path / ".env",
    }


def run(dirs, *argv) -> int:
    return cli.main(
        [
            "--output-dir",
            str(dirs["output"]),
            "--voiceprints-dir",
            str(dirs["voiceprints"]),
            "--env-file",
            str(dirs["env"]),
            *argv,
        ]
    )
