"""调用转写接口，把每个音视频文件的识别结果保存为 JSON 文件。

用法示例：
    uv run scripts/transcribe_to_json.py meeting.mp3 -o output -l zh
"""

import argparse
import http.client
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# 输入为文件夹时，只处理这些扩展名的文件
MEDIA_EXTENSIONS = frozenset(
    ".aac .flac .m4a .mp3 .ogg .opus .wav .wma "
    ".avi .flv .m4v .mkv .mov .mp4 .webm .wmv".split()
)

CHUNK_SIZE = 1024 * 1024


class ServiceUnavailableError(Exception):
    """无法连接到转写服务。"""


class TranscriptionError(Exception):
    """单个文件转写失败。"""


def default_url() -> str:
    """根据与服务端相同的环境变量生成默认地址。"""
    host = os.environ.get("TRANSCRIBE_HOST", "127.0.0.1")
    if host == "0.0.0.0":
        host = "127.0.0.1"
    elif ":" in host:
        host = f"[{host}]"
    port = os.environ.get("TRANSCRIBE_PORT", "8000")
    return f"http://{host}:{port}"


def collect_files(inputs: list[Path]) -> list[Path]:
    """展开输入路径：文件直接保留，文件夹则取其中的音视频文件。"""
    files: list[Path] = []
    for path in inputs:
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            found = sorted(
                item
                for item in path.iterdir()
                if item.is_file()
                and not item.name.startswith(".")
                and item.suffix.lower() in MEDIA_EXTENSIONS
            )
            if not found:
                raise ValueError(f"文件夹中没有找到音视频文件：{path}")
            files.extend(found)
        else:
            raise ValueError(f"找不到文件或文件夹：{path}")
    return files


def plan_outputs(files: list[Path], output_dir: Path) -> list[tuple[Path, Path]]:
    """为每个输入文件确定输出路径，并提前发现重名冲突。"""
    plan: list[tuple[Path, Path]] = []
    seen: dict[str, Path] = {}
    for path in files:
        target = output_dir / f"{path.stem}.json"
        # macOS 和 Windows 的文件名通常不区分大小写
        key = target.name.lower()
        if key in seen:
            raise ValueError(
                f"{seen[key]} 和 {path} 会写入同一个文件 {target}，请分开处理"
            )
        seen[key] = path
        plan.append((path, target))
    return plan


def request_transcription(
    base_url: str,
    path: Path,
    language: str | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """把文件以 multipart/form-data 格式上传到 /transcriptions。"""
    url = urlsplit(base_url)
    connection_class = (
        http.client.HTTPSConnection
        if url.scheme == "https"
        else http.client.HTTPConnection
    )

    boundary = uuid.uuid4().hex
    head = ""
    if language:
        head += (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="language"\r\n\r\n'
            f"{language}\r\n"
        )
    # 服务端不使用文件名，这里用固定名称，避免特殊字符带来的问题
    head += (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="upload"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    )
    head_bytes = head.encode()
    tail_bytes = f"\r\n--{boundary}--\r\n".encode()

    with path.open("rb") as file:
        size = os.fstat(file.fileno()).st_size
        connection = connection_class(url.netloc, timeout=timeout)
        try:
            try:
                connection.connect()
            except OSError as exc:
                raise ServiceUnavailableError(str(exc)) from exc

            try:
                connection.putrequest("POST", f"{url.path.rstrip('/')}/transcriptions")
                connection.putheader(
                    "Content-Type", f"multipart/form-data; boundary={boundary}"
                )
                connection.putheader(
                    "Content-Length", str(len(head_bytes) + size + len(tail_bytes))
                )
                connection.endheaders(head_bytes)
                # 分块发送，避免把大文件整个读进内存
                while chunk := file.read(CHUNK_SIZE):
                    connection.send(chunk)
                connection.send(tail_bytes)
                response = connection.getresponse()
                body = response.read()
            except TimeoutError as exc:
                raise TranscriptionError("请求超时") from exc
            except (OSError, http.client.HTTPException) as exc:
                raise TranscriptionError(f"请求失败：{exc}") from exc
        finally:
            connection.close()

    try:
        data = json.loads(body)
    except ValueError:
        data = None

    if response.status != 200:
        detail = data.get("detail") if isinstance(data, dict) else None
        if detail is None:
            detail = body.decode(errors="replace").strip() or response.reason
        raise TranscriptionError(f"接口返回 {response.status}：{detail}")
    if not isinstance(data, dict):
        raise TranscriptionError("接口返回的内容不是有效的 JSON 对象")
    return data


def write_json(target: Path, data: dict[str, Any]) -> None:
    """先写入临时文件再替换，避免中途出错留下不完整的文件。"""
    content = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        tmp_path.replace(target)
    finally:
        tmp_path.unlink(missing_ok=True)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="调用转写接口，把识别结果保存为 JSON 文件。"
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        metavar="路径",
        help="一个或多个音视频文件，或包含音视频文件的文件夹",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output"),
        help="保存 JSON 的文件夹，同名文件会被覆盖（默认：output）",
    )
    parser.add_argument("-l", "--language", help="语言代码，如 zh、en；不填则自动识别")
    parser.add_argument(
        "--url", default=default_url(), help="服务地址（默认：%(default)s）"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        help="等待响应的超时秒数（默认不限时）",
    )
    args = parser.parse_args(argv)

    url = urlsplit(args.url)
    if url.scheme not in ("http", "https") or not url.hostname:
        parser.error(f"服务地址无效：{args.url}，应类似 http://127.0.0.1:8000")
    if args.timeout is not None and args.timeout <= 0:
        parser.error("--timeout 必须大于 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        plan = plan_outputs(collect_files(args.inputs), args.output)
        args.output.mkdir(parents=True, exist_ok=True)
    except (ValueError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    failed = 0
    for index, (path, target) in enumerate(plan, start=1):
        print(f"[{index}/{len(plan)}] 正在转写 {path} ...", flush=True)
        try:
            data = request_transcription(args.url, path, args.language, args.timeout)
            write_json(target, data)
        except ServiceUnavailableError as exc:
            print(
                f"错误：无法连接服务 {args.url}（{exc}），请确认服务已启动",
                file=sys.stderr,
            )
            return 1
        except (TranscriptionError, OSError) as exc:
            failed += 1
            print(f"  失败：{exc}", file=sys.stderr)
            continue
        print(f"  已保存到 {target}")

    print(f"完成：成功 {len(plan) - failed} 个，失败 {failed} 个")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n已取消", file=sys.stderr)
        sys.exit(130)
