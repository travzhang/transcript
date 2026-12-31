"""调用普通转写接口，等每个文件转写完成后，把识别结果保存为 JSON 文件。

用法示例：
    uv run scripts/transcribe_to_json.py meeting.mp3 -o output -l zh
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from common import TranscriptionError, open_transcription, parse_args, run


def transcribe(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    """调用 /transcriptions 接口，返回完整的识别结果。"""
    with open_transcription("/transcriptions", path, args) as response:
        body = response.read()
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise TranscriptionError("接口返回的内容不是有效的 JSON 对象")
    return data


def main(argv: list[str] | None = None) -> int:
    description = "调用普通转写接口，把识别结果保存为 JSON 文件。"
    return run(parse_args(argv, description, default_max_length="0"), transcribe)


if __name__ == "__main__":
    sys.exit(main())
