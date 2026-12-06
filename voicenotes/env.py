"""環境設定：讀 .env、檢查 token、隱私相關的環境變數。

huggingface_hub、faster_whisper、pyannote 在 import 時就讀取這些環境變數，
所以 prepare_environment() 必須在 import 它們之前呼叫。這個模組本身不 import 它們。
"""

from __future__ import annotations

import os
from pathlib import Path

DIARIZATION_REPO = "pyannote/speaker-diarization-community-1"
ASR_REPOS = {
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}

TOKEN_HELP = """找不到 Hugging Face token，需要它才能下載說話者分段模型（免費）：
  1. 到 https://huggingface.co 註冊或登入。
  2. 打開 https://huggingface.co/pyannote/speaker-diarization-community-1 ，填表並同意使用條款。
  3. 到 https://huggingface.co/settings/tokens 建立一個 Read 權限的 token。
  4. 在專案資料夾建立 .env 檔，寫一行：HF_TOKEN=hf_你的token"""


class SetupError(Exception):
    """環境或模型沒準備好，任何檔案都還沒處理。結束碼 2。"""


def load_dotenv(path: Path) -> dict[str, str]:
    """解析 KEY=VALUE 格式，忽略空行和 # 開頭的行。已經存在的環境變數不覆蓋。"""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:  # 行尾註解：HF_TOKEN=hf_x  # 我的 token
            value = value.split(" #", 1)[0].strip()
        values[key] = value
        os.environ.setdefault(key, value)
    return values


def get_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if not token.strip():
        raise SetupError(TOKEN_HELP)
    return token.strip()


def hf_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def is_cached(repo: str) -> bool:
    snapshots = hf_cache_dir() / f"models--{repo.replace('/', '--')}" / "snapshots"
    return snapshots.is_dir() and any(snapshots.iterdir())


def required_repos(asr_model: str | None) -> list[str]:
    repos = [DIARIZATION_REPO]
    if asr_model in ASR_REPOS:
        repos.append(ASR_REPOS[asr_model])
    return repos


def prepare_environment(asr_model: str | None, online: bool = False) -> bool:
    """關閉 pyannote 使用統計；模型都已下載且沒有 --online 時改成離線模式。回傳是否離線。"""
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    offline = not online and all(is_cached(repo) for repo in required_repos(asr_model))
    os.environ["HF_HUB_OFFLINE"] = "1" if offline else "0"
    return offline
