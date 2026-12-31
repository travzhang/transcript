"""基于 whisper.cpp 的语音转写逻辑。"""

import shutil
import subprocess
import tempfile
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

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

    def transcribe(self, path: Path, language: str | None = None) -> Transcription:
        audio = load_audio(path)
        duration = audio.size / SAMPLE_RATE

        params = whisper_cpp.whisper_full_default_params(
            whisper_cpp.whisper_sampling_strategy.WHISPER_SAMPLING_GREEDY
        )
        params.print_progress = False
        # 不输出 [BLANK_AUDIO] 之类的非语音标记
        params.suppress_nst = True
        # 空字符串表示自动识别；仅支持英文的模型无法识别语言，固定使用英文
        params.language = (language or "") if self._multilingual else "en"

        with self._lock:
            code = whisper_cpp.whisper_full(self._context, params, audio, audio.size)
            if code != 0:
                raise RuntimeError(f"whisper.cpp 推理失败，返回码：{code}")
            if self._multilingual:
                language_id = whisper_cpp.whisper_full_lang_id(self._context)
                language = whisper_cpp.whisper_lang_str(language_id)
            else:
                language = "en"
            # 每项依次为开始时间、结束时间（单位均为 10 毫秒）和 UTF-8 文本
            raw_segments = [
                (
                    whisper_cpp.whisper_full_get_segment_t0(self._context, i),
                    whisper_cpp.whisper_full_get_segment_t1(self._context, i),
                    whisper_cpp.whisper_full_get_segment_text(self._context, i),
                )
                for i in range(whisper_cpp.whisper_full_n_segments(self._context))
            ]

        def to_seconds(timestamp: int) -> float:
            # whisper.cpp 会把短音频补足后再识别，时间戳可能超出实际时长
            return round(min(timestamp / 100, duration), 3)

        return Transcription(
            # 先拼接再解码：单词间的空格在各段开头，多字节字符也可能被拆到两段
            text=decode_text(b"".join(text for _, _, text in raw_segments)),
            language=language,
            duration=round(duration, 3),
            segments=[
                Segment(to_seconds(start), to_seconds(end), decode_text(text))
                for start, end, text in raw_segments
            ],
        )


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


def decode_text(data: bytes) -> str:
    """把 whisper.cpp 输出的文本解码为字符串，并去掉首尾空格。"""
    return data.decode("utf-8", errors="replace").strip()


def is_supported_language(code: str) -> bool:
    """判断 Whisper 是否支持该语言代码。"""
    return code in LANGUAGES
