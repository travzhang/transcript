import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import whisper
from whisper.audio import SAMPLE_RATE
from whisper.tokenizer import LANGUAGES


class InvalidMediaError(Exception):
    """The file contains no audio that ffmpeg can decode."""


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcription:
    text: str
    language: str
    duration: float
    segments: list[Segment]


class Transcriber(Protocol):
    def transcribe(self, path: Path, language: str | None = None) -> Transcription: ...


class WhisperTranscriber:
    def __init__(self, model_name: str, device: str | None = None) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is required but was not found on PATH")
        self._model = whisper.load_model(model_name, device=device)
        # A Whisper model keeps per-call decoding state, so calls must not overlap.
        self._lock = threading.Lock()

    def transcribe(self, path: Path, language: str | None = None) -> Transcription:
        try:
            audio = whisper.load_audio(str(path))
        except RuntimeError as exc:
            raise InvalidMediaError("file contains no decodable audio") from exc
        if audio.size == 0:
            raise InvalidMediaError("file contains no audio samples")

        with self._lock:
            result = self._model.transcribe(
                audio,
                language=language,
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
    return code in LANGUAGES
