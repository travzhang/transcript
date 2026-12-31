"""基于 Whisper 的语音转写逻辑。"""

import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import whisper
from whisper.audio import SAMPLE_RATE
from whisper.tokenizer import LANGUAGES


class InvalidMediaError(Exception):
    """文件中没有 ffmpeg 能解码的音频。"""


@dataclass(frozen=True)
class Segment:
    """一段识别结果，start 和 end 的单位为秒。"""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcription:
    """完整的转写结果，duration 为音频总时长（秒）。"""

    text: str
    language: str
    duration: float
    segments: list[Segment]


class Transcriber(Protocol):
    """转写器需要实现的接口。"""

    def transcribe(self, path: Path, language: str | None = None) -> Transcription: ...


class WhisperTranscriber:
    """使用 Whisper 模型进行转写。"""

    def __init__(self, model_name: str, device: str | None = None) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("未找到 ffmpeg，请先安装并确保它在 PATH 中")
        self._model = whisper.load_model(model_name, device=device)
        # Whisper 模型会保存单次调用的解码状态，因此同一时间只能处理一个请求。
        self._lock = threading.Lock()

    def transcribe(self, path: Path, language: str | None = None) -> Transcription:
        # 用 ffmpeg 解码音频；视频文件会自动提取音轨
        try:
            audio = whisper.load_audio(str(path))
        except RuntimeError as exc:
            raise InvalidMediaError("文件中没有可解码的音频") from exc
        if audio.size == 0:
            raise InvalidMediaError("文件中的音频内容为空")

        with self._lock:
            result = self._model.transcribe(
                audio,
                language=language,
                # 仅在 CUDA 设备上启用半精度推理
                fp16=self._model.device.type == "cuda",
            )

        return Transcription(
            text=result["text"].strip(),
            language=result["language"],
            duration=round(audio.size / SAMPLE_RATE, 3),
            segments=[
                Segment(
                    start=round(float(segment["start"]), 3),
                    end=round(float(segment["end"]), 3),
                    text=segment["text"].strip(),
                )
                for segment in result["segments"]
            ],
        )


def is_supported_language(code: str) -> bool:
    """判断 Whisper 是否支持该语言代码。"""
    return code in LANGUAGES
