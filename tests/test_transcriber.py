import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from transcribe.transcriber import InvalidMediaError, Segment, WhisperTranscriber


class StubModel:
    """模拟 Whisper 模型：记录调用参数并返回固定结果。"""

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
    """用模拟模型替换真实模型，避免下载和加载。"""
    stub = StubModel()
    monkeypatch.setattr("whisper.load_model", lambda name, device=None: stub)
    return stub


def write_wav(path: Path, seconds: float) -> Path:
    """生成指定时长的静音 WAV 文件。"""
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * int(16000 * seconds))
    return path


def test_transcribes_audio(model: StubModel, tmp_path: Path) -> None:
    """正确整理转写结果，并把参数传给模型。"""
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
    """能从视频文件中提取音频。"""
    # 生成一段 1 秒的测试视频，包含纯色画面和正弦波音轨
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
    """拒绝非音视频文件。"""
    path = tmp_path / "upload"
    path.write_text("not a media file")

    with pytest.raises(InvalidMediaError):
        WhisperTranscriber("tiny").transcribe(path)

    assert model.calls == []


def test_rejects_media_without_samples(model: StubModel, tmp_path: Path) -> None:
    """拒绝没有音频内容的文件。"""
    path = write_wav(tmp_path / "upload", seconds=0)

    with pytest.raises(InvalidMediaError):
        WhisperTranscriber("tiny").transcribe(path)

    assert model.calls == []


def test_requires_ffmpeg(model: StubModel, monkeypatch: pytest.MonkeyPatch) -> None:
    """找不到 ffmpeg 时报错。"""
    monkeypatch.setenv("PATH", "")

    with pytest.raises(RuntimeError, match="ffmpeg"):
        WhisperTranscriber("tiny")
