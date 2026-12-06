"""指令列入口：python -m voicenotes <指令>。

結束碼：0 成功；1 有檔案處理失敗或參數錯誤；2 環境或模型沒準備好（沒有處理任何檔案）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .audio import AudioError, to_wav
from .env import SetupError, get_token, load_dotenv, prepare_environment
from .naming import NamingError, apply_names, parse_assignments
from .pipeline import analyze, collect_inputs, dominant_speaker, is_done, output_dir_for, process_file
from .voiceprints import DEFAULT_THRESHOLD, Library

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASR_MODELS = ["large-v3", "large-v3-turbo"]


def make_engine(asr_model: str | None, online: bool):
    """準備環境變數後才 import 模型套件。asr_model 為 None 表示只需要分段模型（enroll）。測試會替換這個函式。"""
    token = get_token()
    offline = prepare_environment(asr_model, online)
    if online:
        print("正在連線 Hugging Face 檢查模型更新…")
    elif not offline:
        print("正在下載模型（第一次執行約 3–4GB，之後離線使用）…")
    from .models import RealEngine

    return RealEngine(asr_model, token)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m voicenotes", description="錄音逐字稿與聲紋辨識")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output", help="輸出資料夾")
    parser.add_argument("--voiceprints-dir", type=Path, default=PROJECT_ROOT / "voiceprints", help="聲紋庫資料夾")
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env", help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("transcribe", help="轉逐字稿並辨識說話者")
    t.add_argument(
        "inputs", nargs="*", type=Path, default=[PROJECT_ROOT / "inbox"], help="音訊檔或資料夾（預設 inbox）"
    )
    t.add_argument("--speakers", type=int, help="已知的說話人數")
    t.add_argument("--model", choices=ASR_MODELS, default="large-v3", help="轉寫模型")
    t.add_argument("--language", help="固定語言，例如 zh、en；不指定則逐段自動偵測")
    t.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="聲紋比對門檻（0–1）")
    t.add_argument("--force", action="store_true", help="重做已處理過的檔案（會覆蓋手動改過的名字）")
    t.add_argument("--online", action="store_true", help="連線檢查並更新模型")

    e = sub.add_parser("enroll", help="用單人錄音登錄聲紋")
    e.add_argument("name")
    e.add_argument("audio", type=Path)
    e.add_argument("--online", action="store_true", help="連線檢查並更新模型")

    n = sub.add_parser("name", help="替說話者命名或更正名字")
    n.add_argument("outdir", type=Path, help="output 底下的資料夾")
    n.add_argument("assignments", nargs="+", help="目前標籤=新名字，例如 說話者1=小明")
    n.add_argument("--no-enroll", action="store_true", help="只改名字，不存入聲紋庫")

    sub.add_parser("speakers", help="列出已登錄的人")

    f = sub.add_parser("forget", help="刪除聲紋")
    f.add_argument("name")
    f.add_argument("--source", type=Path, help="只刪除來自這個錄音的樣本")
    f.add_argument("--yes", action="store_true", help="不詢問直接刪除")
    return parser


def cmd_transcribe(args, library: Library) -> int:
    files, errors = collect_inputs(args.inputs)
    for message in errors:
        print(f"錯誤：{message}")
    todo = [f for f in files if args.force or not is_done(output_dir_for(f, args.output_dir))]
    for skipped in (f for f in files if f not in todo):
        print(f"略過（已處理過，要重做請加 --force）：{skipped.name}")
    if args.force and any(is_done(output_dir_for(f, args.output_dir)) for f in todo):
        print("提醒：--force 會覆蓋輸出檔，包括手動改過的名字。")
    if not todo:
        if not files and not errors:
            print("沒有找到要處理的音訊檔。")
        return 1 if errors else 0

    # 不同資料夾的同名檔案會寫進同一個輸出資料夾，後面的略過
    unique: dict[Path, Path] = {}
    failed = len(errors)
    for src in todo:
        target = output_dir_for(src, args.output_dir)
        if target in unique:
            failed += 1
            print(f"錯誤：{src}：和 {unique[target]} 同名，輸出會互相覆蓋，請先改檔名")
        else:
            unique[target] = src
    todo = list(unique.values())

    engine = make_engine(args.model, args.online)
    for index, src in enumerate(todo, start=1):
        print(f"[{index}/{len(todo)}] 處理中：{src.name}")
        try:
            result = process_file(
                src,
                args.output_dir,
                engine,
                library,
                language=args.language,
                num_speakers=args.speakers,
                threshold=args.threshold,
                convert=to_wav,
            )
        except SetupError:
            raise
        except Exception as error:  # noqa: BLE001 單一檔案失敗不影響其他檔案
            failed += 1
            print(f"錯誤：{src.name}：{error}")
            continue
        names = "、".join(s["label"] for s in result["speakers"]) or "無"
        print(f"  完成 → {output_dir_for(src, args.output_dir)}（說話者：{names}）")
    if failed:
        print(f"有 {failed} 個檔案失敗。")
    return 1 if failed else 0


def cmd_enroll(args, library: Library) -> int:
    if not args.audio.is_file():
        print(f"錯誤：{args.audio}：找不到這個檔案")
        return 1
    engine = make_engine(None, args.online)
    try:
        _, diarization = analyze(args.audio, engine, transcribe=False, convert=to_wav)
    except AudioError as error:
        print(f"錯誤：{args.audio.name}：{error}")
        return 1
    speaker = dominant_speaker(diarization)
    if speaker is None:
        print("錯誤：這段錄音沒有偵測到可以登錄的語音。")
        return 1
    if len(diarization.embeddings) > 1:
        print(f"提醒：錄音裡有 {len(diarization.embeddings)} 位說話者，使用說話最多的那位。")
    library.add_sample(
        args.name,
        diarization.embeddings[speaker],
        diarization.model,
        source_audio=str(args.audio.resolve()),
    )
    print(f"已登錄 {args.name}，目前共 {library.people().get(args.name.strip(), 0)} 個樣本。")
    return 0


def cmd_name(args, library: Library) -> int:
    try:
        messages = apply_names(args.outdir, parse_assignments(args.assignments), library, enroll=not args.no_enroll)
    except NamingError as error:
        print(f"錯誤：{error}")
        return 1
    print("\n".join(messages))
    return 0


def cmd_speakers(args, library: Library) -> int:
    people = library.people()
    if not people:
        print("聲紋庫是空的。用 enroll 或 name 指令登錄。")
    for name, count in people.items():
        print(f"{name}：{count} 個樣本")
    return 0


def cmd_forget(args, library: Library) -> int:
    source = str(args.source.resolve()) if args.source else None
    paths = library.find(args.name, source)
    if not paths:
        print(f"沒有符合的樣本：{args.name}" + (f"（來源 {args.source}）" if source else ""))
        return 1
    print(f"將刪除 {args.name} 的 {len(paths)} 個樣本：")
    for path in paths:
        print(f"  {path.name}")
    if not args.yes and input("確定刪除？輸入 y 確認：").strip().lower() != "y":
        print("已取消，沒有刪除。")
        return 1
    library.remove(paths)
    print("已刪除。")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    load_dotenv(args.env_file)
    library = Library(args.voiceprints_dir)
    commands = {
        "transcribe": cmd_transcribe,
        "enroll": cmd_enroll,
        "name": cmd_name,
        "speakers": cmd_speakers,
        "forget": cmd_forget,
    }
    try:
        return commands[args.command](args, library)
    except SetupError as error:
        print(f"錯誤：{error}")
        return 2
    except ValueError as error:  # 例如名字格式不對
        print(f"錯誤：{error}")
        return 1
