import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
from conftest import JACK, MODEL, FakeEngine, fake_convert, meeting, run, words

from voicenotes import cli, env
from voicenotes.models import transcribe_options
from voicenotes.voiceprints import Library

PROJECT = Path(__file__).resolve().parent.parent


def outputs(dirs, name):
    folder = dirs["output"] / name
    return {p.name for p in folder.iterdir()} if folder.is_dir() else set()


def test_transcribe_writes_three_files_and_recognizes(engine, dirs, capsys):
    # AC-1、AC-4：聲紋庫有 Jack，SPEAKER_00 被認出
    Library(dirs["voiceprints"]).add_sample("Jack", JACK, MODEL)
    (dirs["inbox"] / "meeting.m4a").write_bytes(b"audio")
    assert run(dirs, "transcribe", str(dirs["inbox"])) == 0
    assert outputs(dirs, "meeting.m4a") == {"transcript.md", "transcript.srt", "transcript.json"}
    md = (dirs["output"] / "meeting.m4a" / "transcript.md").read_text(encoding="utf-8")
    assert "**[00:00:00] Jack**：今天看 roadmap" in md
    assert "**[00:00:03] 說話者 1**：好的" in md
    assert "Jack（已辨識，相似度" in md


def test_options_reach_engine(engine, dirs):
    (dirs["inbox"] / "a.wav").write_bytes(b"audio")
    run(dirs, "transcribe", str(dirs["inbox"] / "a.wav"), "--language", "zh", "--speakers", "3")
    assert engine.calls == [("transcribe", "zh"), ("diarize", 3)]


def test_folder_skips_done_and_force_redoes(engine, dirs, capsys):
    # AC-10
    (dirs["inbox"] / "a.mp3").write_bytes(b"audio")
    (dirs["inbox"] / "a.m4a").write_bytes(b"audio")
    (dirs["inbox"] / "notes.txt").write_text("不是音訊")
    (dirs["inbox"] / "sub").mkdir()
    (dirs["inbox"] / "sub" / "b.mp3").write_bytes(b"audio")
    assert run(dirs, "transcribe", str(dirs["inbox"])) == 0
    assert sorted(p.name for p in dirs["output"].iterdir()) == ["a.m4a", "a.mp3"]
    assert len(engine.calls) == 4

    engine.calls.clear()
    assert run(dirs, "transcribe", str(dirs["inbox"])) == 0
    assert engine.calls == []
    assert "略過" in capsys.readouterr().out

    assert run(dirs, "transcribe", str(dirs["inbox"]), "--force") == 0
    assert len(engine.calls) == 4
    assert "會覆蓋輸出檔" in capsys.readouterr().out


def test_half_written_output_is_redone(engine, dirs):
    # AC-10：只有 md 沒有 json，代表上次中途失敗
    (dirs["inbox"] / "a.mp3").write_bytes(b"audio")
    half = dirs["output"] / "a.mp3"
    half.mkdir(parents=True)
    (half / "transcript.md").write_text("half")
    assert run(dirs, "transcribe", str(dirs["inbox"])) == 0
    assert engine.calls
    assert (half / "transcript.json").is_file()


def test_bad_file_continues_and_exits_nonzero(engine, dirs, capsys):
    # AC-11
    (dirs["inbox"] / "a_broken.mp3").write_bytes(b"BROKEN")
    (dirs["inbox"] / "b_good.mp3").write_bytes(b"audio")
    code = run(dirs, "transcribe", str(dirs["inbox"]), str(dirs["inbox"] / "missing.mp3"))
    out = capsys.readouterr().out
    assert code == 1
    assert "a_broken.mp3：ffmpeg 讀不了" in out
    assert "missing.mp3：找不到" in out
    assert outputs(dirs, "b_good.mp3")
    assert not outputs(dirs, "a_broken.mp3")


def test_temp_wav_removed_after_success_and_failure(engine, dirs):
    # AC-11
    (dirs["inbox"] / "a.mp3").write_bytes(b"audio")
    run(dirs, "transcribe", str(dirs["inbox"]))
    assert engine.wavs and not any(p.exists() for p in engine.wavs)

    def crash(wav_path, num_speakers):
        engine.wavs.append(wav_path)
        raise RuntimeError("模型推論失敗")

    engine.diarize = crash
    engine.wavs.clear()
    assert run(dirs, "transcribe", str(dirs["inbox"]), "--force") == 1
    assert engine.wavs and not any(p.exists() for p in engine.wavs)
    assert not any(p.parent.exists() for p in engine.wavs)


def test_missing_token_stops_before_loading_models(dirs, monkeypatch, capsys):
    # AC-11：沒有 token → 結束碼 2，不 import 模型、不處理檔案
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(env, "prepare_environment", lambda *a: pytest.fail("不應該準備模型環境"))
    (dirs["inbox"] / "a.mp3").write_bytes(b"audio")
    assert run(dirs, "transcribe", str(dirs["inbox"])) == 2
    out = capsys.readouterr().out
    assert "huggingface.co/settings/tokens" in out
    assert not dirs["output"].exists()


def test_model_load_failure_exits_2(dirs, monkeypatch, capsys):
    def broken(model, online):
        raise env.SetupError("說話者分段模型載入失敗")

    monkeypatch.setattr(cli, "make_engine", broken)
    (dirs["inbox"] / "a.mp3").write_bytes(b"audio")
    assert run(dirs, "transcribe", str(dirs["inbox"])) == 2


def test_dotenv_token_is_read(dirs, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    dirs["env"].write_text('# 註解\n\nHF_TOKEN="hf_abc"\n', encoding="utf-8")
    env.load_dotenv(dirs["env"])
    assert env.get_token() == "hf_abc"
    monkeypatch.delenv("HF_TOKEN")


def test_privacy_env_set_before_model_import(dirs, monkeypatch, tmp_path):
    # AC-12：import 模型模組的當下，環境變數已經設好
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    for repo in env.required_repos("large-v3"):
        (tmp_path / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / "x").mkdir(parents=True)
    monkeypatch.delenv("PYANNOTE_METRICS_ENABLED", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    seen = {}

    class RecordingEngine:
        def __init__(self, model, token):
            seen.update(metrics=os.environ.get("PYANNOTE_METRICS_ENABLED"), offline=os.environ.get("HF_HUB_OFFLINE"))

    fake_module = types.ModuleType("voicenotes.models")
    fake_module.RealEngine = RecordingEngine
    monkeypatch.setitem(sys.modules, "voicenotes.models", fake_module)
    cli.make_engine("large-v3", online=False)
    assert seen == {"metrics": "0", "offline": "1"}
    cli.make_engine("large-v3", online=True)
    assert seen["offline"] == "0"


def test_offline_only_when_models_cached(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert env.prepare_environment("large-v3") is False
    assert os.environ["HF_HUB_OFFLINE"] == "0"
    for repo in env.required_repos("large-v3"):
        (tmp_path / f"models--{repo.replace('/', '--')}" / "snapshots" / "x").mkdir(parents=True)
    assert env.prepare_environment("large-v3") is True
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert env.prepare_environment("large-v3-turbo") is False  # turbo 還沒下載


def test_importing_cli_does_not_load_model_packages():
    # AC-12：import 時就讀環境變數的套件，不能在設定前被載入
    code = (
        "import sys, voicenotes.cli, voicenotes.pipeline, voicenotes.naming;"
        "print([m for m in ('torch','pyannote','faster_whisper','huggingface_hub') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=PROJECT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_transcribe_options():
    # AC-12：沒指定語言時逐段偵測；開 VAD
    auto = transcribe_options(None)
    assert auto["multilingual"] is True and auto["language"] is None
    assert auto["vad_filter"] is True and auto["word_timestamps"] is True
    fixed = transcribe_options("zh")
    assert fixed["multilingual"] is False and fixed["language"] == "zh"


def test_enroll_uses_dominant_speaker(engine, dirs, capsys):
    # AC-7
    clip = dirs["inbox"] / "jack.m4a"
    clip.write_bytes(b"audio")
    assert run(dirs, "enroll", "Jack", str(clip)) == 0
    assert engine.calls == [("diarize", None)]
    assert run(dirs, "speakers") == 0
    out = capsys.readouterr().out
    assert "Jack：1 個樣本" in out
    library = Library(dirs["voiceprints"])
    # meeting() 裡 SPEAKER_00 說 2.2 秒、SPEAKER_01 說 1.7 秒
    sample = json.loads(library.find("Jack")[0].read_text(encoding="utf-8"))
    assert sample["vector"] == [0.9, 0.1, 0.0]
    assert sample["source_audio"] == str(clip.resolve())


def test_enroll_errors(engine, dirs):
    assert run(dirs, "enroll", "Jack", str(dirs["inbox"] / "missing.m4a")) == 1
    (dirs["inbox"] / "bad.m4a").write_bytes(b"BROKEN")
    assert run(dirs, "enroll", "Jack", str(dirs["inbox"] / "bad.m4a")) == 1
    engine.diarization.turns = []
    (dirs["inbox"] / "silent.m4a").write_bytes(b"audio")
    assert run(dirs, "enroll", "Jack", str(dirs["inbox"] / "silent.m4a")) == 1
    assert Library(dirs["voiceprints"]).people() == {}


def test_name_command_then_recognized_next_time(engine, dirs, capsys):
    # AC-8 + 流程：命名後下次自動認出
    (dirs["inbox"] / "a.mp3").write_bytes(b"audio")
    run(dirs, "transcribe", str(dirs["inbox"]))
    assert run(dirs, "name", str(dirs["output"] / "a.mp3"), "說話者9=小明") == 1  # 不存在
    assert "目前的說話者：說話者 1、說話者 2" in capsys.readouterr().out
    assert run(dirs, "name", str(dirs["output"] / "a.mp3"), "說話者2=小明") == 0
    labels = {
        s["id"]: s["label"]
        for s in json.loads((dirs["output"] / "a.mp3" / "transcript.json").read_text(encoding="utf-8"))["speakers"]
    }
    assert "小明" in labels.values()
    assert run(dirs, "transcribe", str(dirs["inbox"]), "--force") == 0
    md = (dirs["output"] / "a.mp3" / "transcript.md").read_text(encoding="utf-8")
    assert "小明（已辨識" in md


def test_forget_requires_confirmation(dirs, capsys, monkeypatch):
    # AC-9
    library = Library(dirs["voiceprints"])
    library.add_sample("小明", JACK, MODEL, source_audio=str((dirs["inbox"] / "a.m4a").resolve()))
    library.add_sample("小明", JACK, MODEL, source_audio=str((dirs["inbox"] / "b.m4a").resolve()))
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    assert run(dirs, "forget", "小明") == 1
    assert library.people() == {"小明": 2}
    assert run(dirs, "forget", "小明", "--source", str(dirs["inbox"] / "a.m4a"), "--yes") == 0
    assert library.people() == {"小明": 1}
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    assert run(dirs, "forget", "小明") == 0
    assert library.people() == {}
    assert run(dirs, "forget", "沒有這個人", "--yes") == 1


def test_speakers_empty(dirs, capsys):
    assert run(dirs, "speakers") == 0
    assert "聲紋庫是空的" in capsys.readouterr().out


def test_fake_engine_default_is_two_speakers():
    assert set(FakeEngine().diarization.embeddings) == {"SPEAKER_00", "SPEAKER_01"}


def test_simplified_text_converted_in_pipeline(dirs, monkeypatch):
    # AC-5：簡繁轉換有接進流程
    transcription, _ = meeting()
    transcription.words = words((0.5, 1.0, "软件"), (1.0, 1.5, "开发"))
    fake = FakeEngine(transcription=transcription)
    monkeypatch.setattr(cli, "make_engine", lambda model, online: fake)
    monkeypatch.setattr(cli, "to_wav", fake_convert)
    (dirs["inbox"] / "a.mp3").write_bytes(b"audio")
    assert run(dirs, "transcribe", str(dirs["inbox"])) == 0
    md = (dirs["output"] / "a.mp3" / "transcript.md").read_text(encoding="utf-8")
    assert "軟件開發" in md and "软件" not in md


def test_threshold_option_is_used(engine, dirs):
    Library(dirs["voiceprints"]).add_sample("Jack", JACK, MODEL)
    (dirs["inbox"] / "a.mp3").write_bytes(b"audio")
    assert run(dirs, "transcribe", str(dirs["inbox"]), "--threshold", "0.999") == 0
    md = (dirs["output"] / "a.mp3" / "transcript.md").read_text(encoding="utf-8")
    assert "Jack" not in md


def test_only_missing_file_exits_nonzero(engine, dirs):
    # AC-11
    assert run(dirs, "transcribe", str(dirs["inbox"] / "missing.mp3")) == 1
    assert engine.calls == []


def test_no_diarization_turns_uses_one_speaker(dirs, monkeypatch):
    from voicenotes.types import Diarization

    fake = FakeEngine(diarization=Diarization(turns=[], embeddings={}, model=MODEL))
    monkeypatch.setattr(cli, "make_engine", lambda model, online: fake)
    monkeypatch.setattr(cli, "to_wav", fake_convert)
    (dirs["inbox"] / "a.mp3").write_bytes(b"audio")
    assert run(dirs, "transcribe", str(dirs["inbox"])) == 0
    md = (dirs["output"] / "a.mp3" / "transcript.md").read_text(encoding="utf-8")
    assert "**[00:00:00] 說話者 1**：今天看 roadmap好的" in md
    assert "** **" not in md and "**[00:00:00] **" not in md


def test_same_name_in_two_folders(engine, dirs, tmp_path, capsys):
    other = tmp_path / "other"
    other.mkdir()
    (dirs["inbox"] / "a.mp3").write_bytes(b"audio")
    (other / "a.mp3").write_bytes(b"audio")
    assert run(dirs, "transcribe", str(dirs["inbox"] / "a.mp3"), str(other / "a.mp3")) == 1
    assert "同名" in capsys.readouterr().out
    assert len(engine.calls) == 2  # 只處理第一個
    source = json.loads((dirs["output"] / "a.mp3" / "transcript.json").read_text(encoding="utf-8"))["source"]
    assert source == str((dirs["inbox"] / "a.mp3").resolve())


def test_enroll_only_needs_diarization_model(dirs, monkeypatch):
    requested = []

    def fake_make_engine(model, online):
        requested.append(model)
        return FakeEngine()

    monkeypatch.setattr(cli, "make_engine", fake_make_engine)
    monkeypatch.setattr(cli, "to_wav", fake_convert)
    (dirs["inbox"] / "jack.m4a").write_bytes(b"audio")
    assert run(dirs, "enroll", "Jack", str(dirs["inbox"] / "jack.m4a")) == 0
    assert requested == [None]
    assert env.required_repos(None) == [env.DIARIZATION_REPO]


def test_download_message(dirs, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty"))
    fake_module = types.ModuleType("voicenotes.models")
    fake_module.RealEngine = lambda model, token: None
    monkeypatch.setitem(sys.modules, "voicenotes.models", fake_module)
    cli.make_engine("large-v3", online=False)
    assert "正在下載模型" in capsys.readouterr().out
    cli.make_engine("large-v3", online=True)
    assert "檢查模型更新" in capsys.readouterr().out


def test_silent_cluster_does_not_take_name(dirs, monkeypatch):
    # 沒分到字的群組（SPEAKER_09）和 Jack 更像，也不能佔走 Jack
    _, diarization = meeting()
    diarization.embeddings["SPEAKER_09"] = list(JACK)
    fake = FakeEngine(diarization=diarization)
    monkeypatch.setattr(cli, "make_engine", lambda model, online: fake)
    monkeypatch.setattr(cli, "to_wav", fake_convert)
    Library(dirs["voiceprints"]).add_sample("Jack", JACK, MODEL)
    (dirs["inbox"] / "a.mp3").write_bytes(b"audio")
    assert run(dirs, "transcribe", str(dirs["inbox"])) == 0
    md = (dirs["output"] / "a.mp3" / "transcript.md").read_text(encoding="utf-8")
    assert "**[00:00:00] Jack**" in md


def test_model_failure_during_processing_stops_with_2(engine, dirs):
    # 模型在處理第一個檔案時才下載失敗：結束碼 2，不繼續處理其他檔案
    def broken(wav_path, language):
        raise env.SetupError("轉寫模型載入失敗")

    engine.transcribe = broken
    (dirs["inbox"] / "a.mp3").write_bytes(b"audio")
    (dirs["inbox"] / "b.mp3").write_bytes(b"audio")
    assert run(dirs, "transcribe", str(dirs["inbox"])) == 2
    assert engine.calls == []


def test_relative_source_path_for_forget(dirs, monkeypatch):
    library = Library(dirs["voiceprints"])
    library.add_sample("小明", JACK, MODEL, source_audio=str((dirs["inbox"] / "a.m4a").resolve()))
    monkeypatch.chdir(dirs["inbox"].parent)
    assert run(dirs, "forget", "小明", "--source", "inbox/a.m4a", "--yes") == 0
    assert library.people() == {}


def test_dotenv_inline_comment(dirs, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    dirs["env"].write_text("HF_TOKEN=hf_abc  # 我的 token\n", encoding="utf-8")
    env.load_dotenv(dirs["env"])
    assert env.get_token() == "hf_abc"
    monkeypatch.delenv("HF_TOKEN")
