"""基于 whisper.cpp 的语音转写逻辑。"""

import asyncio
import codecs
import shutil
import subprocess
import tempfile
import threading
import weakref
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

# pywhispercpp 的高层接口不返回识别出的语言，也会忽略推理失败的返回码，
# 因此这里直接使用它提供的 whisper.cpp C API。
import _pywhispercpp as whisper_cpp
import numpy as np
from pywhispercpp.constants import AVAILABLE_MODELS
from pywhispercpp.utils import download_model

SAMPLE_RATE = whisper_cpp.WHISPER_SAMPLE_RATE
MODELS_DIR = Path.home() / ".cache" / "whisper"
# 常用简称对应的 whisper.cpp 模型名称
MODEL_ALIASES = {"large": "large-v3", "turbo": "large-v3-turbo"}
LANGUAGES = frozenset(
    whisper_cpp.whisper_lang_str(i)
    for i in range(whisper_cpp.whisper_lang_max_id() + 1)
)
# 书写时单词之间不加空格的语言：中文、粤语、日语、泰语、老挝语、缅甸语、高棉语、藏语
UNSPACED_LANGUAGES = frozenset({"zh", "yue", "ja", "th", "lo", "my", "km", "bo"})
# whisper.cpp 只根据开头 30 秒的音频识别语言
LANGUAGE_DETECTION_SAMPLES = 30 * SAMPLE_RATE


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


@dataclass(frozen=True)
class StreamStart:
    """流式转写的第一个事件，包含语言和音频总时长（秒）。"""

    language: str
    duration: float


@dataclass(frozen=True)
class StreamEnd:
    """流式转写的最后一个事件，包含完整的识别文本。"""

    text: str


StreamEvent = StreamStart | Segment | StreamEnd


class Transcriber(Protocol):
    """转写器需要实现的接口。

    max_length 为每段文字的最大字符数，0 表示不限制。
    """

    def transcribe(
        self, path: Path, language: str | None = None, max_length: int = 0
    ) -> Transcription: ...

    def stream(
        self, path: Path, language: str | None = None, max_length: int = 0
    ) -> AsyncIterator[StreamEvent]:
        """解码音频后立即返回，识别结果通过返回的迭代器逐段给出。"""
        ...


class WhisperTranscriber:
    """使用 whisper.cpp 进行转写。"""

    def __init__(self, model_name: str, device: str | None = None) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("未找到 ffmpeg，请先安装并确保它在 PATH 中")
        if device not in (None, "cpu"):
            raise ValueError(f"不支持的推理设备：{device}，只能填 cpu 或不设置")

        model_path = resolve_model(model_name)
        params = whisper_cpp.whisper_context_default_params()
        # 启用后，没有可用的 GPU 时 whisper.cpp 会自动改用 CPU
        params.use_gpu = device != "cpu"
        try:
            self._context = whisper_cpp.whisper_init_from_file_with_params(
                str(model_path), params
            )
        except RuntimeError as exc:
            raise RuntimeError(
                f"无法加载模型 {model_path}，文件可能已损坏或不是 ggml 格式"
            ) from exc
        # 必须在进程退出前释放模型，否则 Metal 后端会在退出时崩溃
        weakref.finalize(self, whisper_cpp.whisper_free, self._context)
        self._multilingual = bool(whisper_cpp.whisper_is_multilingual(self._context))
        # 识别结果保存在模型的上下文中，因此同一时间只能处理一个请求。
        self._lock = threading.Lock()

    def transcribe(
        self, path: Path, language: str | None = None, max_length: int = 0
    ) -> Transcription:
        events: list[StreamEvent] = []
        self._run(load_audio(path), language, max_length, events.append)
        start, *segments, end = events
        return Transcription(end.text, start.language, start.duration, segments)

    def stream(
        self, path: Path, language: str | None = None, max_length: int = 0
    ) -> AsyncIterator[StreamEvent]:
        # 在返回迭代器之前解码，调用方可以在开始输出前就得知文件无效
        return self._stream(load_audio(path), language, max_length)

    async def _stream(
        self, audio: np.ndarray, language: str | None, max_length: int
    ) -> AsyncIterator[StreamEvent]:
        """在单独的线程中推理，把产生的事件转交给事件循环。"""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[StreamEvent | Exception] = asyncio.Queue()
        cancelled = threading.Event()

        def emit(event: StreamEvent | Exception) -> None:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, event)

        def work() -> None:
            try:
                self._run(audio, language, max_length, emit, cancelled.is_set)
            except Exception as exc:
                emit(exc)

        threading.Thread(target=work, name="transcribe-stream").start()
        try:
            while True:
                event = await queue.get()
                if isinstance(event, Exception):
                    raise event
                yield event
                if isinstance(event, StreamEnd):
                    return
        finally:
            # 客户端提前断开时停止推理，让排队的请求尽快开始
            cancelled.set()

    def _run(
        self,
        audio: np.ndarray,
        language: str | None,
        max_length: int,
        emit: Callable[[StreamEvent], None],
        is_cancelled: Callable[[], bool] = lambda: False,
    ) -> None:
        """执行推理，每产生一个事件就调用一次 emit。"""
        duration = audio.size / SAMPLE_RATE
        # 多字节字符可能被拆到两段，增量解码器会把不完整的部分留给下一段
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        texts: list[str] = []

        def to_seconds(timestamp: int) -> float:
            # 时间戳的单位为 10 毫秒。whisper.cpp 会把短音频补足后再识别，
            # 因此时间戳可能超出实际时长
            return round(min(timestamp / 100, duration), 3)

        def on_new_segments(_: object, count: int) -> None:
            total = whisper_cpp.whisper_full_n_segments(self._context)
            for i in range(total - count, total):
                start = whisper_cpp.whisper_full_get_segment_t0(self._context, i)
                end = whisper_cpp.whisper_full_get_segment_t1(self._context, i)
                text = whisper_cpp.whisper_full_get_segment_text(self._context, i)
                texts.append(decoder.decode(text))
                emit(Segment(to_seconds(start), to_seconds(end), texts[-1].strip()))

        with self._lock:
            if is_cancelled():
                return
            language = self._resolve_language(audio, language, is_cancelled)
            emit(StreamStart(language, round(duration, 3)))

            params = self._create_params(language, is_cancelled)
            whisper_cpp.assign_new_segment_callback(params, on_new_segments)
            if max_length > 0:
                params.max_len = max_length
                # 限制长度依赖词级时间戳
                params.token_timestamps = True
                # 只在空格处切分，避免切断单词；没有空格的语言则可在任意词元间切分
                params.split_on_word = language not in UNSPACED_LANGUAGES
            self._infer(params, audio)

        # 单词间的空格在各段开头，因此直接拼接各段的原始文本
        emit(StreamEnd("".join(texts).strip()))

    def _resolve_language(
        self, audio: np.ndarray, language: str | None, is_cancelled: Callable[[], bool]
    ) -> str:
        """返回转写使用的语言，未指定时自动识别。"""
        if not self._multilingual:
            # 仅支持英文的模型无法识别语言
            return "en"
        if language:
            return language
        params = self._create_params("", is_cancelled)
        params.detect_language = True
        self._infer(params, audio[:LANGUAGE_DETECTION_SAMPLES])
        language_id = whisper_cpp.whisper_full_lang_id(self._context)
        return whisper_cpp.whisper_lang_str(language_id)

    def _create_params(self, language: str, is_cancelled: Callable[[], bool]) -> Any:
        """创建推理参数，language 为空字符串时表示自动识别。"""
        params = whisper_cpp.whisper_full_default_params(
            whisper_cpp.whisper_sampling_strategy.WHISPER_SAMPLING_GREEDY
        )
        params.language = language
        params.print_progress = False
        # 不输出 [BLANK_AUDIO] 之类的非语音标记
        params.suppress_nst = True
        whisper_cpp.assign_abort_callback(params, is_cancelled)
        return params

    def _infer(self, params: Any, audio: np.ndarray) -> None:
        code = whisper_cpp.whisper_full(self._context, params, audio, audio.size)
        if code != 0:
            raise RuntimeError(f"whisper.cpp 推理失败，返回码：{code}")


def resolve_model(name: str) -> Path:
    """返回模型文件的路径；name 为模型名称且本地没有时自动下载。"""
    if Path(name).is_file():
        return Path(name)
    name = MODEL_ALIASES.get(name, name)
    if name not in AVAILABLE_MODELS:
        available = "、".join([*MODEL_ALIASES, *AVAILABLE_MODELS])
        raise ValueError(f"找不到模型 {name}，可选的模型有：{available}")

    path = MODELS_DIR / f"ggml-{name}.bin"
    if not path.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        # 下载完成后再移到最终位置，避免中途退出时留下不完整的模型文件
        with tempfile.TemporaryDirectory(dir=MODELS_DIR, prefix="download-") as tmp:
            Path(download_model(name, tmp)).replace(path)
    return path


def load_audio(path: Path) -> np.ndarray:
    """用 ffmpeg 把音频解码为 16 kHz 单声道；视频文件会自动提取音轨。"""
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path)]
    command += ["-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0:
        raise InvalidMediaError("文件中没有可解码的音频")
    if not result.stdout:
        raise InvalidMediaError("文件中的音频内容为空")
    return np.frombuffer(result.stdout, np.int16).astype(np.float32) / 32768


def is_supported_language(code: str) -> bool:
    """判断 Whisper 是否支持该语言代码。"""
    return code in LANGUAGES
