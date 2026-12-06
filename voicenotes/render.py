"""組出 transcript.json 的內容，以及由它產生 Markdown 和 SRT。"""

from __future__ import annotations

from datetime import datetime

from .align import cues, paragraphs
from .types import Diarization, Word

UNKNOWN_PREFIX = "說話者 "
NO_SPEECH = "（沒有偵測到語音）"
RECOGNIZED = "recognized"
UNKNOWN = "unknown"
MANUAL = "manual"


def first_appearance(words: list[Word], all_speakers: list[str]) -> list[str]:
    """依首次發言排序；沒有發言的說話者排在最後。"""
    order: list[str] = []
    for word in words:
        if word.speaker and word.speaker not in order:
            order.append(word.speaker)
    return order + [s for s in all_speakers if s not in order]


def build_result(
    source: str,
    source_name: str,
    words: list[Word],
    duration: float,
    languages: list[str],
    diarization: Diarization,
    matches: dict[str, tuple[str, float]],
    processed_at: datetime | None = None,
) -> dict:
    speaker_ids = sorted(set(diarization.embeddings) | {w.speaker for w in words if w.speaker})
    speakers = []
    unknown_count = 0
    for speaker_id in first_appearance(words, speaker_ids):
        entry = {"id": speaker_id, "embedding": diarization.embeddings.get(speaker_id)}
        if speaker_id in matches:
            name, similarity = matches[speaker_id]
            entry.update(label=name, status=RECOGNIZED, similarity=round(similarity, 4))
        else:
            unknown_count += 1
            entry.update(label=f"{UNKNOWN_PREFIX}{unknown_count}", status=UNKNOWN, similarity=None)
        speakers.append(entry)
    return {
        "version": 1,
        "source": source,
        "source_name": source_name,
        "duration": round(duration, 3),
        "processed_at": (processed_at or datetime.now()).isoformat(timespec="seconds"),
        "languages": languages,
        "embedding_model": diarization.model,
        "speakers": speakers,
        "words": [
            {"start": round(w.start, 3), "end": round(w.end, 3), "text": w.text, "speaker": w.speaker} for w in words
        ],
    }


def _words(result: dict) -> list[Word]:
    return [Word(w["start"], w["end"], w["text"], w["speaker"]) for w in result["words"]]


def _labels(result: dict) -> dict[str, str]:
    return {s["id"]: s["label"] for s in result["speakers"]}


def _speaks(result: dict) -> set[str]:
    return {w["speaker"] for w in result["words"] if w["text"].strip()}


def clock(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def srt_time(seconds: float) -> str:
    millis = round(seconds * 1000)
    hours, rest = divmod(millis, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _speaker_summary(speaker: dict) -> str:
    if speaker["status"] == RECOGNIZED:
        return f"{speaker['label']}（已辨識，相似度 {speaker['similarity']:.2f}）"
    if speaker["status"] == MANUAL:
        return f"{speaker['label']}（手動命名）"
    return f"{speaker['label']}（未登錄）"


def render_md(result: dict) -> str:
    processed = datetime.fromisoformat(result["processed_at"])
    speaking = _speaks(result)
    summary = "、".join(_speaker_summary(s) for s in result["speakers"] if s["id"] in speaking)
    lines = [
        f"# {result['source_name']}",
        "",
        f"- 長度：{clock(result['duration'])}",
        f"- 處理時間：{processed:%Y-%m-%d %H:%M}",
        f"- 說話者：{summary or '無'}",
        "",
        "## 逐字稿",
        "",
    ]
    labels = _labels(result)
    paras = paragraphs(_words(result))
    if not paras:
        lines += [NO_SPEECH, ""]
    for para in paras:
        lines += [f"**[{clock(para.start)}] {labels.get(para.speaker, para.speaker)}**：{para.text}", ""]
    return "\n".join(lines)


def render_srt(result: dict) -> str:
    labels = _labels(result)
    blocks = []
    for index, cue in enumerate(cues(_words(result)), start=1):
        blocks.append(
            f"{index}\n{srt_time(cue.start)} --> {srt_time(cue.end)}\n"
            f"{labels.get(cue.speaker, cue.speaker)}：{cue.text}\n"
        )
    return "\n".join(blocks)
