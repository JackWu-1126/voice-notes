"""事後命名或更正說話者名字。只改 transcript.json 的標籤，再由它重新產生 md 和 srt。"""

from __future__ import annotations

import re
from pathlib import Path

from .pipeline import load_result, write_outputs
from .render import MANUAL, UNKNOWN_PREFIX
from .voiceprints import Library, check_name


class NamingError(Exception):
    """參數有問題，輸出檔沒有被修改。"""


_UNKNOWN = re.compile(r"^說話者\s*(\d+)$")


def canonical_label(label: str) -> str:
    """「說話者1」和「說話者 1」視為同一個標籤。"""
    label = label.strip()
    found = _UNKNOWN.match(label)
    return f"{UNKNOWN_PREFIX}{found.group(1)}" if found else label


def parse_assignments(items: list[str]) -> list[tuple[str, str]]:
    pairs = []
    for item in items:
        if "=" not in item:
            raise NamingError(f"「{item}」格式不對，要寫成 目前標籤=新名字，例如 說話者1=小明")
        old, new = item.split("=", 1)
        try:
            new = check_name(new)
        except ValueError as error:
            raise NamingError(str(error)) from error
        pairs.append((canonical_label(old), new))
    return pairs


def apply_names(outdir: Path, assignments: list[tuple[str, str]], library: Library, enroll: bool = True) -> list[str]:
    """回傳要顯示給使用者的訊息。有任何問題時丟出 NamingError，不改任何檔案。"""
    if not (outdir / "transcript.json").is_file():
        raise NamingError(f"{outdir} 裡沒有 transcript.json，請確認是 output 底下的資料夾")
    result = load_result(outdir)
    by_label = {s["label"]: s for s in result["speakers"]}
    available = "、".join(by_label) or "（沒有說話者）"

    renamed: dict[str, str] = {}  # 說話者代號 → 新名字
    for old, new in assignments:
        if old not in by_label:
            raise NamingError(f"這個檔案沒有「{old}」。目前的說話者：{available}")
        speaker_id = by_label[old]["id"]
        if speaker_id in renamed and renamed[speaker_id] != new:
            raise NamingError(f"「{old}」被指定了兩個不同的名字")
        renamed[speaker_id] = new

    final = {s["id"]: renamed.get(s["id"], s["label"]) for s in result["speakers"]}
    seen: dict[str, str] = {}
    for speaker_id, label in final.items():
        if label in seen:
            raise NamingError(f"「{label}」已經是這個檔案裡另一位說話者的名字，沒有修改任何檔案")
        seen[label] = speaker_id

    messages = []
    changed = []
    for speaker in result["speakers"]:
        if speaker["id"] in renamed:
            messages.append(f"{speaker['label']} → {renamed[speaker['id']]}")
            speaker.update(label=renamed[speaker["id"]], status=MANUAL, similarity=None)
            changed.append(speaker)
    # 輸出檔寫成功後才登錄聲紋：寫入失敗時聲紋庫不會多出樣本
    write_outputs(outdir, result)
    model = result.get("embedding_model")
    if enroll:
        for speaker in changed:
            new = speaker["label"]
            if not speaker.get("embedding") or not model:
                messages.append(f"  {new}：這位說話者沒有聲紋向量，沒有登錄")
                continue
            saved = library.add_sample(
                new,
                speaker["embedding"],
                model,
                source_audio=result.get("source"),
                source_output=str(outdir.resolve()),
                source_speaker=speaker["id"],
            )
            messages.append(f"  已登錄 {new} 的聲紋" if saved else f"  {new} 已經登錄過這段聲紋，略過")
    return messages
