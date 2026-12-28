import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from transcribe.transcriber import InvalidMediaError, Segment, WhisperTranscriber


class StubModel:
    device = SimpleNamespace(type="cpu")

    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, dict[str, Any]]] = []

    def transcribe(self, audio: np.ndarray, **options: Any) -> dict[str, Any]:
        self.calls.append((audio, options))
        return {
            "text": " hello world",
            "language": "en",
            "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": " hello world"}],
        }


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> StubModel:
    stub = StubModel()
    monkeypatch.setattr("whisper.load_model", lambda name, device=None: stub)
    return stub


def write_wav(path: Path, seconds: float) -> Path:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * int(16000 * seconds))
    return path


def test_transcribes_audio(model: StubModel, tmp_path: Path) -> None:
    path = write_wav(tmp_path / "upload", seconds=1)

    result = WhisperTranscriber("tiny").transcribe(path, "en")

    assert result.text == "hello world"
    assert result.language == "en"
    assert result.duration == 1.0
    assert result.segments == [Segment(start=0.0, end=1.0, text="hello world")]
    [(audio, options)] = model.calls
    assert audio.shape == (16000,)
    assert options == {"language": "en", "fp16": False}


def test_extracts_audio_from_video(model: StubModel, tmp_path: Path) -> None:
    path = tmp_path / "video.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error"]
        + ["-f", "lavfi", "-i", "color=size=64x64:duration=1"]
        + ["-f", "lavfi", "-i", "sine=duration=1"]
        + ["-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )

    result = WhisperTranscriber("tiny").transcribe(path)

    assert result.duration == pytest.approx(1.0, abs=0.1)


def test_rejects_non_media_file(model: StubModel, tmp_path: Path) -> None:
    path = tmp_path / "upload"
    path.write_text("not a media file")

    with pytest.raises(InvalidMediaError):
        WhisperTranscriber("tiny").transcribe(path)

    assert model.calls == []


def test_rejects_media_without_samples(model: StubModel, tmp_path: Path) -> None:
    path = write_wav(tmp_path / "upload", seconds=0)

    with pytest.raises(InvalidMediaError):
        WhisperTranscriber("tiny").transcribe(path)

    assert model.calls == []


def test_requires_ffmpeg(model: StubModel, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "")

    with pytest.raises(RuntimeError, match="ffmpeg"):
        WhisperTranscriber("tiny")
