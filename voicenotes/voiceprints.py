"""聲紋庫：存在 voiceprints/<名字>/<樣本>.json，以及和聲紋庫比對。"""

from __future__ import annotations

import json
import math
import re
import uuid
from datetime import datetime
from pathlib import Path

DEFAULT_THRESHOLD = 0.55
_BAD_NAME = re.compile(r'[\\/:*?"<>|]')


def normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0:
        return list(vector)
    return [x / norm for x in vector]


def cosine(a: list[float], b: list[float]) -> float:
    a, b = normalize(a), normalize(b)
    return sum(x * y for x, y in zip(a, b))


def mean_vector(vectors: list[list[float]]) -> list[float]:
    """先各自正規化再平均，最後再正規化一次。"""
    normed = [normalize(v) for v in vectors]
    size = len(normed[0])
    return normalize([sum(v[i] for v in normed) / len(normed) for i in range(size)])


def check_name(name: str) -> str:
    name = name.strip()
    if not name or _BAD_NAME.search(name) or name in {".", ".."}:
        raise ValueError(f'名字「{name}」不能用：不能是空的，也不能包含 \\ / : * ? " < > |')
    return name


class Library:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _samples(self, name: str | None = None) -> list[tuple[str, Path, dict]]:
        if not self.root.is_dir():
            return []
        people = [self.root / name] if name else sorted(p for p in self.root.iterdir() if p.is_dir())
        result = []
        for person in people:
            if not person.is_dir():
                continue
            for path in sorted(person.glob("*.json")):
                result.append((person.name, path, json.loads(path.read_text(encoding="utf-8"))))
        return result

    def add_sample(
        self,
        name: str,
        vector: list[float],
        model: str,
        source_audio: str | None = None,
        source_output: str | None = None,
        source_speaker: str | None = None,
    ) -> Path | None:
        """存一個樣本。同一個輸出資料夾的同一位說話者已經登錄到這個名字時不重複存，回傳 None。"""
        name = check_name(name)
        if source_output and source_speaker:
            for _, _, data in self._samples(name):
                if data.get("source_output") == source_output and data.get("source_speaker") == source_speaker:
                    return None
        folder = self.root / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}.json"
        data = {
            "name": name,
            "model": model,
            "vector": list(vector),
            "source_audio": source_audio,
            "source_output": source_output,
            "source_speaker": source_speaker,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return path

    def people(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for name, _, _ in self._samples():
            counts[name] = counts.get(name, 0) + 1
        return counts

    def centroids(self, model: str) -> dict[str, list[float]]:
        """每個人用同一個聲紋模型的樣本算平均向量；其他模型的樣本不參與。"""
        grouped: dict[str, list[list[float]]] = {}
        for name, _, data in self._samples():
            if data.get("model") == model:
                grouped.setdefault(name, []).append(data["vector"])
        return {name: mean_vector(vectors) for name, vectors in grouped.items()}

    def find(self, name: str, source_audio: str | None = None) -> list[Path]:
        """要刪除的樣本：這個人的全部樣本，或來源錄音完整路徑相同的樣本。"""
        name = check_name(name)
        return [
            path
            for _, path, data in self._samples(name)
            if source_audio is None or data.get("source_audio") == source_audio
        ]

    def remove(self, paths: list[Path]) -> None:
        for path in paths:
            path.unlink()
            folder = path.parent
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()


def match(
    speaker_vectors: dict[str, list[float]],
    centroids: dict[str, list[float]],
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, tuple[str, float]]:
    """回傳 說話者代號 → (名字, 相似度)。相似度高的配對先配，每個人最多配給一位說話者。"""
    pairs = sorted(
        (
            (cosine(vector, centroid), speaker, name)
            for speaker, vector in speaker_vectors.items()
            for name, centroid in centroids.items()
        ),
        reverse=True,
    )
    result: dict[str, tuple[str, float]] = {}
    used_names: set[str] = set()
    for similarity, speaker, name in pairs:
        if similarity < threshold:
            break
        if speaker in result or name in used_names:
            continue
        result[speaker] = (name, similarity)
        used_names.add(name)
    return result
