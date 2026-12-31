# transcribe

一个在本地运行的语音转文字 HTTP 服务。上传音频或视频文件，即可获得识别出的文字、语言和带时间戳的分段结果。

- 基于 [whisper.cpp](https://github.com/ggml-org/whisper.cpp) 在本机完成识别，文件无需上传到第三方服务
- 在搭载 Apple 芯片的 Mac 上自动使用 GPU 加速
- 支持 ffmpeg 能解码的常见音视频格式，如 mp3、m4a、wav、mp4
- 可自动识别语言，也可手动指定
- 支持通过 SSE 逐段返回结果，并可限制每段文字的长度
- 自带网页调试界面，可以直接在浏览器里上传文件试用

## 快速开始

### 1. 安装依赖

需要先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 [ffmpeg](https://ffmpeg.org/)。项目使用 Python 3.12，如果本机没有，uv 会自动下载。

macOS（使用 Homebrew）：

```bash
brew install uv ffmpeg
```

Ubuntu / Debian：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
sudo apt-get install ffmpeg
```

### 2. 获取代码并安装项目依赖

```bash
git clone https://github.com/travzhang/transcript.git
cd transcript
uv sync
```

### 3. 启动服务

```bash
uv run transcribe
```

首次启动时会自动从 Hugging Face 下载 Whisper 模型（默认的 `turbo` 模型约 1.6 GB），请耐心等待。模型保存在 `~/.cache/whisper`，之后启动无需重新下载。终端出现 `Uvicorn running on http://127.0.0.1:8000` 即表示启动成功，按 `Ctrl+C` 停止服务。

如果只想快速体验，可以先用体积更小的 `tiny` 模型：

```bash
TRANSCRIBE_MODEL=tiny uv run transcribe
```

### 4. 试用

在浏览器中打开 <http://127.0.0.1:8000/docs>，展开 `POST /transcriptions`，点击 **Try it out**，选择文件后点击 **Execute** 即可看到结果。

也可以在另一个终端里用命令行调用，项目自带了一段英文示例音频：

```bash
curl -F "file=@tests/fixtures/speech.m4a" http://127.0.0.1:8000/transcriptions
```

## 接口说明

### `GET /health`

检查服务是否正常运行。

```bash
curl http://127.0.0.1:8000/health
```

```json
{"status": "ok"}
```

### `POST /transcriptions`

转写音频或视频文件。请求格式为 `multipart/form-data`，接口会在转写完成后一次性返回结果。

| 参数 | 必填 | 说明 |
| --- | --- | --- |
| `file` | 是 | 音频或视频文件 |
| `language` | 否 | 语言代码，如 `zh`（中文）、`en`（英文）、`ja`（日文）。不填则自动识别 |
| `max_length` | 否 | 每段文字的最大字符数，默认为 `0`，即不限制。详见[限制每段长度](#限制每段长度) |

指定语言的示例：

```bash
curl -F "file=@meeting.mp3" -F "language=zh" http://127.0.0.1:8000/transcriptions
```

返回示例（使用 `tiny` 模型转写示例音频）：

```json
{
  "text": "the quick brown fox jumps over the lazy dog.",
  "language": "en",
  "duration": 2.671,
  "segments": [
    {
      "start": 0.0,
      "end": 2.4,
      "text": "the quick brown fox jumps over the lazy dog."
    }
  ]
}
```

| 字段 | 说明 |
| --- | --- |
| `text` | 完整的识别文本 |
| `language` | 识别出或指定的语言代码 |
| `duration` | 音频总时长，单位为秒 |
| `segments` | 分段结果列表 |
| `segments[].start` | 该段的开始时间，单位为秒 |
| `segments[].end` | 该段的结束时间，单位为秒 |
| `segments[].text` | 该段的识别文本 |

### `POST /transcriptions/stream`

通过 SSE（Server-Sent Events）逐段返回结果，不必等整个文件转写完成。参数与 `/transcriptions` 相同，只是 `max_length` 默认为 `16`。

```bash
curl -N -F "file=@tests/fixtures/speech.m4a" http://127.0.0.1:8000/transcriptions/stream
```

返回示例：

```text
event: start
data: {"language": "en", "duration": 2.671}

event: segment
data: {"start": 0.0, "end": 0.8, "text": "the quick brown"}

event: segment
data: {"start": 0.8, "end": 1.54, "text": "fox jumps over"}

event: segment
data: {"start": 1.54, "end": 2.4, "text": "the lazy dog."}

event: end
data: {"text": "the quick brown fox jumps over the lazy dog."}
```

| 事件 | 说明 |
| --- | --- |
| `start` | 开始转写，包含语言和音频总时长 |
| `segment` | 一段识别结果，字段与 `segments[]` 相同 |
| `end` | 转写完成，包含完整的识别文本 |
| `error` | 转写中途失败，错误信息位于 `detail` 字段。之后不会再有其他事件 |

- 模型每次处理最多 30 秒音频，因此分段会一批一批地到达，而不是逐字返回。
- 等待时间较长时，服务会每 15 秒发送一行以 `:` 开头的注释来保持连接，客户端忽略即可。
- 客户端断开连接后，服务会停止转写该文件。
- 浏览器自带的 `EventSource` 只支持 GET 请求，无法上传文件，网页中请使用 `fetch` 读取响应流。

### 限制每段长度

`max_length` 按字符计数，而不是按字节：一个汉字、假名、字母、标点或空格都算 1 个字符。例如 `16` 表示日语每段最多 16 个字，英语则大约只有 3 个单词，建议设为 `42` 左右。

这是 whisper.cpp 的实验性功能，只按长度切分，不考虑语义：

- 中文、日语等单词间没有空格的语言，可能会在词语中间切开，标点也可能出现在下一段开头。
- 英语等语言只在空格处切分，因此单个较长的单词可能超出限制。

### 错误码

| 状态码 | 原因 |
| --- | --- |
| `400` | 文件为空，或文件中没有可解码的音频 |
| `413` | 文件超过大小限制 |
| `422` | 未上传文件，或参数无效，如语言代码不受支持 |

错误信息位于返回内容的 `detail` 字段中：

```json
{"detail": "文件为空"}
```

## 用脚本批量转写并保存为 JSON

`scripts` 文件夹中有两个脚本，都会把每个文件的识别结果保存为单独的 JSON 文件，例如 `meeting.mp3` 对应 `meeting.json`。使用前请先启动服务。

| 脚本 | 调用的接口 | 特点 |
| --- | --- | --- |
| `transcribe_to_json.py` | `/transcriptions` | 等每个文件转写完成后保存结果 |
| `transcribe_stream_to_json.py` | `/transcriptions/stream` | 边转写边打印识别出的分段，完成后保存结果 |

两个脚本的参数和 JSON 格式相同，只是每段长度的默认值不同。

```bash
# 转写单个文件，结果保存到 output/meeting.json
uv run scripts/transcribe_to_json.py meeting.mp3

# 指定输出文件夹和语言
uv run scripts/transcribe_to_json.py meeting.mp3 -o results -l zh

# 转写多个文件，或某个文件夹里的全部音视频文件
uv run scripts/transcribe_to_json.py a.mp3 b.mp4
uv run scripts/transcribe_to_json.py recordings/

# 实时查看识别结果，每段最多 20 个字符
uv run scripts/transcribe_stream_to_json.py meeting.mp3 -l ja -m 20
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `路径` | 必填 | 一个或多个文件或文件夹。传入文件夹时只处理其中常见格式的音视频文件，不包含子文件夹 |
| `-o`, `--output` | `output` | 保存 JSON 的文件夹，不存在时自动创建 |
| `-l`, `--language` | 自动识别 | 语言代码，如 `zh`、`en` |
| `-m`, `--max-length` | 普通脚本为 `0`，流式脚本为 `16` | 每段文字的最大字符数，`0` 表示不限制 |
| `--url` | `http://127.0.0.1:8000` | 服务地址，默认值会跟随 `TRANSCRIBE_HOST` 和 `TRANSCRIBE_PORT` |
| `--timeout` | 不限时 | 等待服务返回数据的超时秒数 |

输出文件夹里已有的同名 JSON 文件会被覆盖。某个文件转写失败时，脚本会打印错误并继续处理其余文件，最后以非零状态码退出。

## 配置

通过环境变量修改配置，例如：

```bash
TRANSCRIBE_MODEL=small TRANSCRIBE_PORT=9000 uv run transcribe
```

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TRANSCRIBE_MODEL` | `turbo` | Whisper 模型名称，也可以填写本地 ggml 模型文件的路径 |
| `TRANSCRIBE_DEVICE` | 自动选择 | 默认在 GPU 可用时使用 GPU，否则使用 CPU。设为 `cpu` 时只使用 CPU |
| `TRANSCRIBE_MAX_UPLOAD_MB` | `500` | 上传文件的大小上限，单位为 MB |
| `TRANSCRIBE_HOST` | `127.0.0.1` | 监听地址。默认只允许本机访问，设为 `0.0.0.0` 可允许其他设备访问 |
| `TRANSCRIBE_PORT` | `8000` | 监听端口 |

### 选择模型

可选的多语言模型有 `tiny`、`base`、`small`、`medium`、`large` 和 `turbo`。一般来说，模型越大识别越准确，占用的内存越多、速度也越慢。默认的 `turbo` 是 `large-v3` 的加速版本，兼顾速度和准确度。

带 `.en` 后缀的模型（如 `base.en`）只支持英文，转写中文时请选择不带该后缀的模型。

如果内存或磁盘空间有限，可以使用量化模型，如 `large-v3-turbo-q5_0`。量化模型体积更小，但准确度可能略有下降。填写不存在的模型名称时，启动报错信息会列出全部可选模型。

whisper.cpp 使用 ggml 格式的模型，不能加载 OpenAI Whisper 的 `.pt` 模型文件。

### 在 Linux 上使用 NVIDIA GPU

Linux 上默认安装的 `pywhispercpp`（whisper.cpp 的 Python 绑定）只支持 CPU。如需使用 NVIDIA GPU，请先安装 CUDA 和 C++ 编译工具，再从源码重新编译：

```bash
GGML_CUDA=1 uv sync --reinstall-package pywhispercpp --no-binary-package pywhispercpp
```

## 注意事项

- 服务同一时间只处理一个转写任务，其他请求会排队等待。
- 长音频或大模型可能需要较长时间，调用方请适当调大超时时间。
- 服务没有身份验证。如需开放给其他设备访问，请仅在可信网络中使用，或在前面加一层带鉴权的反向代理。
- 上传的文件会暂存到临时目录，处理结束后自动删除。

## 项目结构

```text
src/transcribe/
├── __init__.py                   # 启动入口
├── app.py                        # HTTP 接口
├── config.py                     # 配置读取
└── transcriber.py                # Whisper 转写逻辑
scripts/
├── common.py                     # 两个脚本共用的逻辑
├── transcribe_to_json.py         # 调用普通接口并把结果保存为 JSON
└── transcribe_stream_to_json.py  # 调用 SSE 接口，实时打印并保存结果
tests/
├── fixtures/                     # 测试用的示例音频
├── test_app.py                   # 接口测试
├── test_transcriber.py           # 转写逻辑测试
├── test_scripts.py               # 脚本测试
└── test_integration.py           # 使用真实模型的集成测试
.github/workflows/ci.yml          # GitHub Actions 自动检查流程
pyproject.toml                    # 项目依赖和工具配置
```

## 开发

```bash
uv run pytest                  # 运行单元测试（需要已安装 ffmpeg）
uv run pytest -m integration   # 运行集成测试，会下载并运行 tiny 模型
uv run ruff check              # 代码检查
uv run ruff format             # 格式化代码
```

推送到 `main` 分支或提交 Pull Request 时，GitHub Actions 会自动执行以上检查和测试。
