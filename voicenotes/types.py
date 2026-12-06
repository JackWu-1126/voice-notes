"""模組之間傳遞的資料型別。只用標準庫，測試不需要載入模型。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Word:
    start: float
    end: float
    text: str
    speaker: str | None = None


@dataclass
class Turn:
    start: float
    end: float
    speaker: str


@dataclass
class Transcription:
    words: list[Word]
    duration: float
    languages: list[str] = field(default_factory=list)


@dataclass
class Diarization:
    turns: list[Turn]
    # 說話者代號（例如 SPEAKER_00）對應聲紋向量
    embeddings: dict[str, list[float]]
    model: str


@dataclass
class Paragraph:
    start: float
    end: float
    speaker: str
    text: str
