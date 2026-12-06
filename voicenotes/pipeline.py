"""處理流程：轉檔 → 轉寫 → 分段 → 分配說話者 → 比對聲紋 → 寫出輸出檔。

模型透過 engine 傳入（需要 transcribe、diarize 兩個方法），測試時換成替身。
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from .align import assign_speakers
from .audio import to_wav
from .render import build_result, render_md, render_srt
from .types import Diarization, Transcription, Word
from .voiceprints import DEFAULT_THRESHOLD, Library, match

AUDIO_EXTENSIONS = {
    ".mp3",
    ".m4a",
    ".wav",
    ".mp4",
    ".aac",
    ".flac",
    ".ogg",
    ".opus",
    ".webm",
    ".wma",
    ".mov",
    ".mkv",
}
FALLBACK_SPEAKER = "SPEAKER_00"


class Engine(Protocol):
    def transcribe(self, wav_path: Path, language: str | None) -> Transcription: ...

    def diarize(self, wav_path: Path, num_speakers: int | None) -> Diarization: ...


_converter = None


def to_traditional(text: str) -> str:
    """簡體字形轉繁體字形（s2tw），不改用詞。"""
    global _converter
    if _converter is None:
        from opencc import OpenCC

        _converter = OpenCC("s2tw")
    return _converter.convert(text)


def output_dir_for(src: Path, out_root: Path) -> Path:
    """用含副檔名的檔名，a.mp3 和 a.m4a 不會互相覆蓋。"""
    return out_root / src.name


def is_done(outdir: Path) -> bool:
    return (outdir / "transcript.json").is_file()


def collect_inputs(paths: list[Path]) -> tuple[list[Path], list[str]]:
    """展開資料夾（只看第一層的音訊檔）。回傳 (要處理的檔案, 錯誤訊息)。"""
    files: list[Path] = []
    errors: list[str] = []
    for path in paths:
        if path.is_dir():
            files += sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS)
        elif path.is_file():
            files.append(path)
        else:
            errors.append(f"{path}：找不到這個檔案或資料夾")
    return files, errors


OUTPUT_FILES = ("transcript.md", "transcript.srt", "transcript.json")


def write_outputs(outdir: Path, result: dict) -> None:
    """三個檔案都先寫成 .tmp，全部成功才替換，json 最後替換。

    第一次處理時 json 出現才代表完成；已經有 json 時（例如 name 指令），
    寫入中途失敗也不會失去原本的 json（裡面有聲紋向量和手動命名）。
    """
    contents = {
        "transcript.md": render_md(result),
        "transcript.srt": render_srt(result),
        "transcript.json": json.dumps(result, ensure_ascii=False, indent=1),
    }
    outdir.mkdir(parents=True, exist_ok=True)
    temps: list[Path] = []
    try:
        for name in OUTPUT_FILES:
            tmp = outdir / f"{name}.tmp"
            temps.append(tmp)
            tmp.write_text(contents[name], encoding="utf-8")
        for name in OUTPUT_FILES:
            (outdir / f"{name}.tmp").replace(outdir / name)
    finally:
        for tmp in temps:
            tmp.unlink(missing_ok=True)


def load_result(outdir: Path) -> dict:
    return json.loads((outdir / "transcript.json").read_text(encoding="utf-8"))


def analyze(
    src: Path,
    engine: Engine,
    language: str | None = None,
    num_speakers: int | None = None,
    convert: Callable[[Path, Path], None] = to_wav,
    transcribe: bool = True,
) -> tuple[Transcription | None, Diarization]:
    """轉檔後跑模型。暫存 WAV 不論成功或失敗都會刪除。"""
    tmp = Path(tempfile.mkdtemp(prefix="voicenotes-"))
    try:
        wav = tmp / "audio.wav"
        convert(src, wav)
        transcription = engine.transcribe(wav, language) if transcribe else None
        diarization = engine.diarize(wav, num_speakers)
        return transcription, diarization
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def process_file(
    src: Path,
    out_root: Path,
    engine: Engine,
    library: Library,
    language: str | None = None,
    num_speakers: int | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    convert: Callable[[Path, Path], None] = to_wav,
) -> dict:
    transcription, diarization = analyze(src, engine, language, num_speakers, convert)
    assert transcription is not None
    words = [Word(w.start, w.end, to_traditional(w.text)) for w in transcription.words]
    words = assign_speakers(words, diarization.turns)
    if not diarization.turns:
        words = [Word(w.start, w.end, w.text, FALLBACK_SPEAKER) for w in words]
    # 只比對有分到字的說話者，避免沒講話的群組佔走登錄者的名字
    speaking = {w.speaker for w in words if w.text.strip()}
    vectors = {s: v for s, v in diarization.embeddings.items() if s in speaking}
    matches = match(vectors, library.centroids(diarization.model), threshold)
    result = build_result(
        source=str(src.resolve()),
        source_name=src.name,
        words=words,
        duration=transcription.duration,
        languages=transcription.languages,
        diarization=diarization,
        matches=matches,
    )
    write_outputs(output_dir_for(src, out_root), result)
    return result


def dominant_speaker(diarization: Diarization) -> str | None:
    """說話時間最長、而且有聲紋向量的說話者。"""
    totals: dict[str, float] = {}
    for turn in diarization.turns:
        if turn.speaker in diarization.embeddings:
            totals[turn.speaker] = totals.get(turn.speaker, 0.0) + turn.end - turn.start
    if not totals:
        return None
    return max(totals, key=lambda s: totals[s])
