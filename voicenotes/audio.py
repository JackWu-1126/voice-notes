"""用 ffmpeg 把任何音訊轉成 16kHz 單聲道 16-bit WAV，並讀成波形。"""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

SAMPLE_RATE = 16000


class AudioError(Exception):
    pass


def to_wav(src: Path, dst: Path) -> None:
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-sample_fmt",
        "s16",
        str(dst),
    ]
    try:
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
    except FileNotFoundError as error:
        raise AudioError("找不到 ffmpeg，請先安裝 ffmpeg 並加入 PATH") from error
    if completed.returncode != 0 or not dst.is_file():
        detail = (completed.stderr or "").strip().splitlines()
        raise AudioError(f"ffmpeg 讀不了這個檔案：{detail[-1] if detail else '未知原因'}")


def read_wav(path: Path):
    """回傳 (float32 numpy 陣列, 取樣率)。不用 torchaudio.load，避開 torchcodec。"""
    import numpy as np

    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise AudioError("WAV 必須是單聲道 16-bit")
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return samples, rate
