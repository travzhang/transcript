import asyncio
import subprocess
import threading
import time
import wave
from collections.abc import Callable
from contextlib import aclosing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from transcribe.transcriber import (
    InvalidMediaError,
    Segment,
    StreamEnd,
    StreamEvent,
    StreamStart,
    WhisperTranscriber,
    resolve_model,
)


class StubWhisper:
    """模拟 whisper.cpp 的 C API：记录调用参数并返回固定结果。"""

    whisper_sampling_strategy = SimpleNamespace(WHISPER_SAMPLING_GREEDY=0)

    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, SimpleNamespace]] = []
        self.detections: list[np.ndarray] = []
        self.context_params = SimpleNamespace(use_gpu=True)
        self.multilingual = True
        self.code = 0
        # 每项依次为开始时间、结束时间（单位均为 10 毫秒）和文本
        self.segments = [(0, 100, b" hello world")]
        self.finished_segments = 0
        # 设为 True 时，输出全部分段后继续推理，直到被取消
        self.endless = False
        self.aborted = threading.Event()

    def whisper_context_default_params(self) -> SimpleNamespace:
        return self.context_params

    def whisper_init_from_file_with_params(
        self, path: str, params: SimpleNamespace
    ) -> object:
        return object()

    def whisper_free(self, context: object) -> None:
        pass

    def whisper_is_multilingual(self, context: object) -> int:
        return int(self.multilingual)

    def whisper_full_default_params(self, strategy: int) -> SimpleNamespace:
        return SimpleNamespace(detect_language=False)

    def assign_new_segment_callback(
        self, params: SimpleNamespace, callback: Callable[[object, int], None]
    ) -> None:
        params.on_new_segments = callback

    def assign_abort_callback(
        self, params: SimpleNamespace, callback: Callable[[], bool]
    ) -> None:
        params.should_abort = callback

    def whisper_full(
        self, context: object, params: SimpleNamespace, audio: np.ndarray, size: int
    ) -> int:
        assert size == audio.size
        if params.detect_language:
            self.detections.append(audio)
            return self.code
        self.calls.append((audio, params))
        for count in range(1, len(self.segments) + 1):
            self.finished_segments = count
            params.on_new_segments(context, 1)
        while self.endless:
            if params.should_abort():
                self.aborted.set()
                return -9
            time.sleep(0.001)
        return self.code

    def whisper_full_lang_id(self, context: object) -> int:
        return 1

    def whisper_lang_str(self, language_id: int) -> str:
        return {1: "zh"}[language_id]

    def whisper_full_n_segments(self, context: object) -> int:
        return self.finished_segments

    def whisper_full_get_segment_t0(self, context: object, index: int) -> int:
        return self.segments[index][0]

    def whisper_full_get_segment_t1(self, context: object, index: int) -> int:
        return self.segments[index][1]

    def whisper_full_get_segment_text(self, context: object, index: int) -> bytes:
        return self.segments[index][2]


@pytest.fixture
def whisper(monkeypatch: pytest.MonkeyPatch) -> StubWhisper:
    """用模拟的 C API 替换真实的 whisper.cpp，避免下载和加载模型。"""
    stub = StubWhisper()
    monkeypatch.setattr("transcribe.transcriber.whisper_cpp", stub)
    return stub


@pytest.fixture
def model(whisper: StubWhisper, tmp_path: Path) -> str:
    """返回一个占位模型文件的路径。"""
    path = tmp_path / "model.bin"
    path.touch()
    return str(path)


def write_wav(path: Path, seconds: float) -> Path:
    """生成指定时长的静音 WAV 文件。"""
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * int(16000 * seconds))
    return path


def test_transcribes_audio(whisper: StubWhisper, model: str, tmp_path: Path) -> None:
    """正确整理转写结果，并把参数传给 whisper.cpp。"""
    path = write_wav(tmp_path / "upload", seconds=1)

    result = WhisperTranscriber(model).transcribe(path, "zh")

    assert result.text == "hello world"
    assert result.language == "zh"
    assert result.duration == 1.0
    assert result.segments == [Segment(start=0.0, end=1.0, text="hello world")]
    [(audio, params)] = whisper.calls
    assert audio.shape == (16000,)
    assert audio.dtype == np.float32
    assert params.language == "zh"
    assert params.suppress_nst is True


def test_detects_language(whisper: StubWhisper, model: str, tmp_path: Path) -> None:
    """未指定语言时自动识别，并返回识别出的语言。"""
    path = write_wav(tmp_path / "upload", seconds=1)

    result = WhisperTranscriber(model).transcribe(path)

    assert result.language == "zh"
    assert len(whisper.detections) == 1
    [(_, params)] = whisper.calls
    assert params.language == "zh"


def test_detects_language_from_beginning(
    whisper: StubWhisper, model: str, tmp_path: Path
) -> None:
    """只用开头 30 秒识别语言，转写时仍使用完整音频。"""
    path = write_wav(tmp_path / "upload", seconds=31)

    WhisperTranscriber(model).transcribe(path)

    assert [audio.size for audio in whisper.detections] == [30 * 16000]
    assert [audio.size for audio, _ in whisper.calls] == [31 * 16000]


@pytest.mark.parametrize("language", [None, "zh"])
def test_english_only_model(
    whisper: StubWhisper, model: str, tmp_path: Path, language: str | None
) -> None:
    """仅支持英文的模型始终使用英文。"""
    whisper.multilingual = False
    path = write_wav(tmp_path / "upload", seconds=1)

    result = WhisperTranscriber(model).transcribe(path, language)

    assert result.language == "en"
    assert whisper.detections == []
    [(_, params)] = whisper.calls
    assert params.language == "en"


def test_joins_segments(whisper: StubWhisper, model: str, tmp_path: Path) -> None:
    """拼接全文时保留单词间的空格，并还原被拆到两段的字符。"""
    head, tail = "你".encode()[:1], "你".encode()[1:]
    whisper.segments = [
        (0, 50, b" hello"),
        (50, 80, b" world" + head),
        (80, 100, tail + "好".encode()),
    ]
    path = write_wav(tmp_path / "upload", seconds=1)

    result = WhisperTranscriber(model).transcribe(path)

    assert result.text == "hello world你好"
    assert [segment.text for segment in result.segments] == ["hello", "world", "你好"]


@pytest.mark.parametrize(("language", "split_on_word"), [("ja", False), ("en", True)])
def test_limits_segment_length(
    whisper: StubWhisper,
    model: str,
    tmp_path: Path,
    language: str,
    split_on_word: bool,
) -> None:
    """限制每段长度；只有单词间有空格的语言才按单词切分。"""
    path = write_wav(tmp_path / "upload", seconds=1)

    WhisperTranscriber(model).transcribe(path, language, max_length=16)

    [(_, params)] = whisper.calls
    assert params.max_len == 16
    assert params.token_timestamps is True
    assert params.split_on_word is split_on_word


def test_does_not_limit_segment_length_by_default(
    whisper: StubWhisper, model: str, tmp_path: Path
) -> None:
    """默认不限制每段长度。"""
    path = write_wav(tmp_path / "upload", seconds=1)

    WhisperTranscriber(model).transcribe(path)

    [(_, params)] = whisper.calls
    assert not hasattr(params, "max_len")


def test_streams_events(whisper: StubWhisper, model: str, tmp_path: Path) -> None:
    """依次返回开始事件、各个分段和结束事件。"""
    whisper.segments = [(0, 50, b" hello"), (50, 100, b" world")]
    path = write_wav(tmp_path / "upload", seconds=1)

    async def collect() -> list[StreamEvent]:
        return [event async for event in WhisperTranscriber(model).stream(path)]

    assert asyncio.run(collect()) == [
        StreamStart(language="zh", duration=1.0),
        Segment(start=0.0, end=0.5, text="hello"),
        Segment(start=0.5, end=1.0, text="world"),
        StreamEnd(text="hello world"),
    ]


def test_stream_rejects_invalid_file_immediately(
    whisper: StubWhisper, model: str, tmp_path: Path
) -> None:
    """文件无效时在返回迭代器之前就报错。"""
    path = tmp_path / "upload"
    path.write_text("not a media file")

    with pytest.raises(InvalidMediaError):
        WhisperTranscriber(model).stream(path)


def test_stream_reports_inference_failure(
    whisper: StubWhisper, model: str, tmp_path: Path
) -> None:
    """推理失败时，异常会传给读取事件的一方。"""
    whisper.code = -6
    path = write_wav(tmp_path / "upload", seconds=1)

    async def consume() -> None:
        async for _ in WhisperTranscriber(model).stream(path):
            pass

    with pytest.raises(RuntimeError, match="-6"):
        asyncio.run(consume())


def test_closing_stream_stops_inference(
    whisper: StubWhisper, model: str, tmp_path: Path
) -> None:
    """推理未完成就能收到分段；提前关闭时停止推理，之后仍可继续转写。"""
    whisper.endless = True
    path = write_wav(tmp_path / "upload", seconds=1)
    transcriber = WhisperTranscriber(model)

    async def read_first_segment() -> None:
        async with aclosing(transcriber.stream(path)) as events:
            async for event in events:
                if isinstance(event, Segment):
                    assert not whisper.aborted.is_set()
                    return

    asyncio.run(read_first_segment())

    assert whisper.aborted.wait(timeout=5)
    whisper.endless = False
    assert transcriber.transcribe(path).text == "hello world"


def test_limits_timestamps_to_duration(
    whisper: StubWhisper, model: str, tmp_path: Path
) -> None:
    """时间戳不会超出音频的实际时长。"""
    whisper.segments = [(0, 1000, b" hello")]
    path = write_wav(tmp_path / "upload", seconds=0.5)

    result = WhisperTranscriber(model).transcribe(path)

    assert result.segments == [Segment(start=0.0, end=0.5, text="hello")]


def test_reports_inference_failure(
    whisper: StubWhisper, model: str, tmp_path: Path
) -> None:
    """推理失败时报错，而不是返回空结果。"""
    whisper.code = -6
    path = write_wav(tmp_path / "upload", seconds=1)

    with pytest.raises(RuntimeError, match="-6"):
        WhisperTranscriber(model).transcribe(path)


def test_extracts_audio_from_video(
    whisper: StubWhisper, model: str, tmp_path: Path
) -> None:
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

    result = WhisperTranscriber(model).transcribe(path)

    assert result.duration == pytest.approx(1.0, abs=0.1)


def test_rejects_non_media_file(
    whisper: StubWhisper, model: str, tmp_path: Path
) -> None:
    """拒绝非音视频文件。"""
    path = tmp_path / "upload"
    path.write_text("not a media file")

    with pytest.raises(InvalidMediaError):
        WhisperTranscriber(model).transcribe(path)

    assert whisper.calls == []


def test_rejects_media_without_samples(
    whisper: StubWhisper, model: str, tmp_path: Path
) -> None:
    """拒绝没有音频内容的文件。"""
    path = write_wav(tmp_path / "upload", seconds=0)

    with pytest.raises(InvalidMediaError):
        WhisperTranscriber(model).transcribe(path)

    assert whisper.calls == []


def test_requires_ffmpeg(model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """找不到 ffmpeg 时报错。"""
    monkeypatch.setenv("PATH", "")

    with pytest.raises(RuntimeError, match="ffmpeg"):
        WhisperTranscriber(model)


@pytest.mark.parametrize(("device", "use_gpu"), [(None, True), ("cpu", False)])
def test_selects_device(
    whisper: StubWhisper, model: str, device: str | None, use_gpu: bool
) -> None:
    """默认启用 GPU，设为 cpu 时关闭。"""
    WhisperTranscriber(model, device)

    assert whisper.context_params.use_gpu is use_gpu


def test_rejects_unknown_device(model: str) -> None:
    """拒绝不支持的推理设备。"""
    with pytest.raises(ValueError, match="cuda"):
        WhisperTranscriber(model, "cuda")


def test_reports_invalid_model_file(tmp_path: Path) -> None:
    """模型文件无效时，报错信息中包含文件路径。"""
    path = tmp_path / "broken.bin"
    path.write_text("not a model")

    with pytest.raises(RuntimeError, match="broken.bin"):
        WhisperTranscriber(str(path))


def test_downloads_model_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """简称会转换为完整的模型名称；已下载的模型不会重复下载。"""
    downloads = []

    def download(name: str, directory: str) -> str:
        downloads.append(name)
        path = Path(directory) / f"ggml-{name}.bin"
        path.write_bytes(b"model")
        return str(path)

    models_dir = tmp_path / "models"
    monkeypatch.setattr("transcribe.transcriber.MODELS_DIR", models_dir)
    monkeypatch.setattr("transcribe.transcriber.download_model", download)

    paths = [resolve_model("turbo"), resolve_model("large-v3-turbo")]

    assert paths == [models_dir / "ggml-large-v3-turbo.bin"] * 2
    assert downloads == ["large-v3-turbo"]
    assert list(models_dir.iterdir()) == [paths[0]]


def test_rejects_unknown_model() -> None:
    """拒绝不存在的模型名称。"""
    with pytest.raises(ValueError, match="huge"):
        resolve_model("huge")
