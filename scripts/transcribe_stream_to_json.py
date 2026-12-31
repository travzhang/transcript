"""调用 SSE 流式转写接口，实时打印识别出的分段，最后把结果保存为 JSON 文件。

用法示例：
    uv run scripts/transcribe_stream_to_json.py meeting.mp3 -o output -l ja -m 16
"""

import argparse
import json
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from common import TranscriptionError, open_transcription, parse_args, run


def parse_events(lines: Iterable[bytes]) -> Iterator[tuple[str, dict[str, Any]]]:
    """解析 SSE 响应，逐个返回事件名和数据。

    只处理本服务用到的格式：每个事件包含一行 event 和一行 JSON 格式的 data。
    """
    name = ""
    for line in lines:
        # 以冒号开头的行是保持连接用的注释，字段名为空，会被忽略
        field, _, value = line.decode().rstrip("\r\n").partition(": ")
        if field == "event":
            name = value
        elif field == "data":
            yield name, json.loads(value)


def transcribe(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    """调用 /transcriptions/stream 接口，返回与普通接口格式相同的识别结果。"""
    start: dict[str, Any] = {}
    segments: list[dict[str, Any]] = []
    with open_transcription("/transcriptions/stream", path, args) as response:
        for name, data in parse_events(response):
            if name == "start":
                start = data
                summary = f"语言：{data['language']}，时长：{data['duration']} 秒"
                print(f"  {summary}", flush=True)
            elif name == "segment":
                segments.append(data)
                times = f"{data['start']:.2f} - {data['end']:.2f}"
                print(f"  [{times}] {data['text']}", flush=True)
            elif name == "end":
                return {"text": data["text"], **start, "segments": segments}
            elif name == "error":
                raise TranscriptionError(data["detail"])
    raise TranscriptionError("连接提前结束，识别结果不完整")


def main(argv: list[str] | None = None) -> int:
    description = "调用 SSE 流式转写接口，实时打印分段，并把结果保存为 JSON 文件。"
    return run(parse_args(argv, description, default_max_length="16"), transcribe)


if __name__ == "__main__":
    sys.exit(main())
