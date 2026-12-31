def main() -> None:
    """读取环境变量中的配置并启动 HTTP 服务。"""
    import uvicorn

    from transcribe.app import create_app
    from transcribe.config import Settings

    settings = Settings.from_env()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)
