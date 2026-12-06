"""把轉寫出來的字分配給說話者，並分段。"""

from __future__ import annotations

from .types import Paragraph, Turn, Word

PARAGRAPH_GAP = 3.0
CUE_MAX_SECONDS = 7.0
CUE_MAX_CHARS = 40


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _distance(word: Word, turn: Turn) -> float:
    if word.end < turn.start:
        return turn.start - word.end
    if word.start > turn.end:
        return word.start - turn.end
    return 0.0


def assign_speakers(words: list[Word], turns: list[Turn]) -> list[Word]:
    """每個字分給重疊最多的說話者；完全沒有重疊時分給時間最近的說話者。"""
    if not turns:
        return [Word(w.start, w.end, w.text, None) for w in words]
    result = []
    for word in words:
        best = max(turns, key=lambda t: _overlap(word.start, word.end, t.start, t.end))
        if _overlap(word.start, word.end, best.start, best.end) <= 0:
            best = min(turns, key=lambda t: _distance(word, t))
        result.append(Word(word.start, word.end, word.text, best.speaker))
    return result


def join_text(words: list[Word]) -> str:
    """faster-whisper 的英文字前面帶空白，中文字沒有，直接接起來即可。"""
    return "".join(w.text for w in words).strip()


def _group(words: list[Word], should_split) -> list[list[Word]]:
    groups: list[list[Word]] = []
    for word in words:
        if not word.text.strip():
            continue
        if groups and not should_split(groups[-1], word):
            groups[-1].append(word)
        else:
            groups.append([word])
    return groups


def paragraphs(words: list[Word], max_gap: float = PARAGRAPH_GAP) -> list[Paragraph]:
    """同一位說話者連續的字合成一段；換人或停頓超過 max_gap 秒就分段。"""

    def split(group: list[Word], word: Word) -> bool:
        last = group[-1]
        return word.speaker != last.speaker or word.start - last.end > max_gap

    return [Paragraph(g[0].start, g[-1].end, g[0].speaker or "", join_text(g)) for g in _group(words, split)]


def cues(
    words: list[Word],
    max_gap: float = PARAGRAPH_GAP,
    max_seconds: float = CUE_MAX_SECONDS,
    max_chars: int = CUE_MAX_CHARS,
) -> list[Paragraph]:
    """字幕用的分段：除了換人和停頓，每條不超過 max_seconds 秒、max_chars 個字。"""

    def split(group: list[Word], word: Word) -> bool:
        last = group[-1]
        if word.speaker != last.speaker or word.start - last.end > max_gap:
            return True
        if word.end - group[0].start > max_seconds:
            return True
        return len(join_text(group + [word])) > max_chars

    return [Paragraph(g[0].start, g[-1].end, g[0].speaker or "", join_text(g)) for g in _group(words, split)]
