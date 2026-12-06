"""真實模型：faster-whisper 轉寫、pyannote 分段。單元測試不會執行這裡，改用替身。

呼叫前必須先執行 env.prepare_environment()。
"""

from __future__ import annotations

import gc
import math
from pathlib import Path

from .audio import read_wav
from .env import DIARIZATION_REPO, SetupError
from .types import Diarization, Transcription, Turn, Word


def transcribe_options(language: str | None) -> dict:
    """沒指定語言時逐段（約 30 秒）偵測語言。開 VAD 避免靜音段產生幻覺文字。"""
    return {
        "language": language,
        "multilingual": language is None,
        "word_timestamps": True,
        "vad_filter": True,
        "condition_on_previous_text": False,
    }


def _device():
    import torch  # 先載入 torch，ctranslate2 才找得到 torch 附帶的 CUDA DLL

    if torch.cuda.is_available():
        return torch, True
    print("提醒：CUDA 不可用，改用 CPU 執行，會慢很多。")
    return torch, False


def _free_gpu(torch) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_error(what: str, error: Exception) -> SetupError:
    return SetupError(
        f"{what}模型載入失敗：{type(error).__name__}: {error}\n"
        "可能原因：網路連不上、還沒到模型頁同意使用條款、token 無效，"
        "或模型還沒下載（第一次執行請確認網路，或加 --online）。"
    )


class RealEngine:
    embedding_model = DIARIZATION_REPO

    def __init__(self, asr_model: str | None, token: str):
        self.asr_model = asr_model
        self.token = token

    def transcribe(self, wav_path: Path, language: str | None) -> Transcription:
        torch, cuda = _device()
        from faster_whisper import WhisperModel

        try:
            model = WhisperModel(
                self.asr_model,
                device="cuda" if cuda else "cpu",
                compute_type="float16" if cuda else "int8",
            )
        except Exception as error:  # 下載或載入失敗
            raise _load_error("轉寫", error) from error
        try:
            # 傳波形而不是路徑：faster-whisper 自己讀檔要用 av，和已安裝的 av 19 不相容
            samples, _ = read_wav(wav_path)
            segments, info = model.transcribe(samples, **transcribe_options(language))
            words = [Word(w.start, w.end, w.word) for segment in segments for w in (segment.words or [])]
            return Transcription(words=words, duration=info.duration, languages=[info.language])
        finally:
            del model
            _free_gpu(torch)

    def diarize(self, wav_path: Path, num_speakers: int | None) -> Diarization:
        torch, cuda = _device()
        from pyannote.audio import Pipeline

        try:
            pipeline = Pipeline.from_pretrained(DIARIZATION_REPO, token=self.token)
        except Exception as error:
            raise _load_error("說話者分段", error) from error
        if pipeline is None:
            raise SetupError("說話者分段模型載入失敗，請確認已到模型頁同意使用條款，且 token 有效。")
        try:
            if cuda:
                pipeline.to(torch.device("cuda"))
            samples, rate = read_wav(wav_path)
            audio = {"waveform": torch.from_numpy(samples).unsqueeze(0), "sample_rate": rate}
            options = {"num_speakers": num_speakers} if num_speakers else {}
            output = pipeline(audio, **options)
            turns = [
                Turn(segment.start, segment.end, speaker)
                for segment, _, speaker in output.exclusive_speaker_diarization.itertracks(yield_label=True)
            ]
            embeddings = {}
            if output.speaker_embeddings is not None:
                for index, label in enumerate(output.speaker_diarization.labels()):
                    vector = [float(x) for x in output.speaker_embeddings[index]]
                    # pyannote 會用全 0 向量補齊多出來的說話者，這種向量沒有用
                    if not any(math.isnan(x) for x in vector) and any(vector):
                        embeddings[label] = vector
            return Diarization(turns=turns, embeddings=embeddings, model=self.embedding_model)
        finally:
            del pipeline
            _free_gpu(torch)
