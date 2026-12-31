"""HTTP 接口：健康检查和音视频转写。"""

import json
import logging
import shutil
import tempfile
from collections.abc import AsyncIterator, Iterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.sse import EventSourceResponse, ServerSentEvent

from transcribe.config import Settings
from transcribe.transcriber import (
    InvalidMediaError,
    Segment,
    StreamEnd,
    StreamEvent,
    StreamStart,
    Transcriber,
    Transcription,
    WhisperTranscriber,
    is_supported_language,
)

logger = logging.getLogger("uvicorn.error")

# 流式接口默认的每段最大字符数
DEFAULT_STREAM_MAX_LENGTH = 16
EVENT_NAMES = {StreamStart: "start", Segment: "segment", StreamEnd: "end"}


def create_app(
    settings: Settings | None = None, transcriber: Transcriber | None = None
) -> FastAPI:
    """创建 FastAPI 应用。transcriber 参数供测试时注入模拟实现。"""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # 启动时加载一次模型，之后所有请求共用
        app.state.transcriber = transcriber or WhisperTranscriber(
            settings.model, settings.device
        )
        yield

    app = FastAPI(title="transcribe", lifespan=lifespan)

    def get_language(
        language: Annotated[
            str | None,
            Form(description="语言代码，如 zh、en；不填则自动识别"),
        ] = None,
    ) -> str | None:
        """校验语言代码。"""
        if language and not is_supported_language(language):
            raise HTTPException(422, f"不支持的语言：{language}")
        return language or None

    def save_upload(
        file: Annotated[UploadFile, File(description="音频或视频文件")],
    ) -> Iterator[Path]:
        """把上传内容存为临时文件供 ffmpeg 读取，请求结束后自动删除。"""
        if not file.size:
            raise HTTPException(400, "文件为空")
        if file.size > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"文件超过 {settings.max_upload_mb} MB 的大小限制")
        with tempfile.TemporaryDirectory(prefix="transcribe-") as tmp:
            path = Path(tmp) / "upload"
            with path.open("wb") as out:
                shutil.copyfileobj(file.file, out)
            yield path

    Language = Annotated[str | None, Depends(get_language)]
    Upload = Annotated[Path, Depends(save_upload)]
    MaxLength = Annotated[
        int, Form(ge=0, description="每段文字的最大字符数，0 表示不限制")
    ]

    def start_stream(
        request: Request,
        language: Language,
        path: Upload,
        max_length: MaxLength = DEFAULT_STREAM_MAX_LENGTH,
    ) -> AsyncIterator[StreamEvent]:
        """开始流式转写。放在依赖中执行，文件无效时才能返回 400 状态码。"""
        try:
            return request.app.state.transcriber.stream(path, language, max_length)
        except InvalidMediaError as exc:
            raise HTTPException(400, str(exc)) from exc

    async def open_stream(
        events: Annotated[AsyncIterator[StreamEvent], Depends(start_stream)],
    ) -> AsyncIterator[AsyncIterator[StreamEvent]]:
        """请求结束后关闭流，客户端提前断开时会随之停止转写。

        不能在接口函数中关闭：客户端断开时它可能停在 yield 处，要等到垃圾回收才会继续。
        """
        async with aclosing(events):
            yield events

    @app.get("/health", summary="健康检查")
    def health() -> dict[str, str]:
        """检查服务是否正常运行。"""
        return {"status": "ok"}

    # 普通的 `def` 会在线程池中运行，推理时不会阻塞事件循环。
    @app.post("/transcriptions", summary="转写音视频")
    def create_transcription(
        request: Request, language: Language, path: Upload, max_length: MaxLength = 0
    ) -> Transcription:
        """上传音频或视频文件，返回识别出的文字和分段时间戳。"""
        try:
            return request.app.state.transcriber.transcribe(path, language, max_length)
        except InvalidMediaError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post(
        "/transcriptions/stream",
        summary="流式转写音视频",
        response_class=EventSourceResponse,
    )
    async def stream_transcription(
        events: Annotated[AsyncIterator[StreamEvent], Depends(open_stream)],
    ) -> AsyncIterator[ServerSentEvent]:
        """上传音频或视频文件，通过 SSE 逐段返回识别结果。

        依次返回一个 start 事件、若干个 segment 事件和一个 end 事件；
        如果中途出错，则以 error 事件结束。
        """
        try:
            async for event in events:
                yield to_sse(EVENT_NAMES[type(event)], asdict(event))
        except Exception:
            # 此时状态码已经发出，只能通过事件告知客户端
            logger.exception("流式转写失败")
            yield to_sse("error", {"detail": "转写失败"})

    return app


def to_sse(name: str, data: dict[str, Any]) -> ServerSentEvent:
    """生成 SSE 事件，data 为 JSON 格式，并保留中文等字符的原文。"""
    return ServerSentEvent(event=name, raw_data=json.dumps(data, ensure_ascii=False))
