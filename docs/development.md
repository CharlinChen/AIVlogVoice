# 开发与测试

[返回首页](../README.md)

从项目根目录执行以下命令。环境准备见[安装与运行](installation.md)，请求路径和参数见[接口参考](api.md)。

## 开发启动

```bash
# 开发：后端
.venv/Scripts/python -m uvicorn backend.main:app --reload --port 28736
# 开发：前端（Vite 28738，/api 代理到 127.0.0.1:28736）
cd frontend && npm run dev

# 构建前端 + 单进程演示部署（FastAPI 直接托管 frontend/dist）
cd frontend && npm run build
cd .. && .venv/Scripts/python -m uvicorn backend.main:app --host 127.0.0.1 --port 28736
# 浏览器打开 http://127.0.0.1:28736/

# 无 GPU/模型联调（假模型）
AIVLOG_FAKE_MODELS=1 .venv/Scripts/python -m uvicorn backend.main:app --port 28736
```

- 默认只绑定 `127.0.0.1`（无鉴权、单用户演示用）；局域网演示自行改 `--host`。
- 服务重启时，未完成的 `queued/running` 任务会被标为 `interrupted`，可在前端或 `POST /api/tasks/{id}/retry` 重试。

## 测试

```bash
.venv/Scripts/python -m pytest tests/ -q
```

测试使用假模型，无需 GPU 或模型下载，覆盖上传、时间轴连续性、试听、编辑、导出和失败回滚。[时间轴测试](../tests/test_timeline.py)还覆盖输出 MP3 重聚类、选择性接受、可调空白阈值以及长片段 MOSS 分块。前端类型和生产构建可用 `npm --prefix frontend run build` 检查。

## 功能

- **上传即处理**：任意 ffmpeg 可读音频（wav/mp3/m4a/aac/flac/ogg 等），每条音频生成独立工作区 `data/workspaces/<task_id>/`
- **音频管线**：中间 WAV 使用 32 位浮点，片段仍输出为 MP3。相同采样率和声道数下，浮点 WAV 的音频数据约占 16 位 PCM 的两倍空间。
  - `preprocess`：ffprobe 读取时长/采样率/声道，生成 16 kHz 单声道 WAV（原始文件只读）
  - `enhance`：ClearerVoice 降噪/人声增强，上传页可选模型，默认 `MossFormerGAN_SE_16K`（分块 + 交叉淡入淡出）
  - `asr`：FunASR `paraformer-zh` + `fsmn-vad` + `ct-punc` + `cam++` 聚类，句子级时间轴；长音频采用分块谱聚类 + 抽样二次聚类（修复 FunASR 在大 embedding 数下的 UMAP 聚类塌缩）
  - `contiguity`：句内大静音拆分、连续时间轴补齐（`low_confidence` / `non_speech` 填充段）、共享边界能量谷底吸附
  - `split`：从 16 kHz 增强音频切出片段；**仅说话人片段**逐片段 `MossFormer2_SR_48K` 升采样 16k→48k，非说话人片段保持 16k；逐片段响度归一（目标 -16 LUFS + 限幅）；MP3 编码（`libmp3lame -q:a 4`，DVD 质量）落盘到 `output/speakers/<speaker_id>/` 或 `output/non_speech/`
  - `finalize`：写 `result.json`（单一事实来源，schema_version=1）
- **可配置**：模型 profile、阈值、编码参数、边界精修参数均在 `configs/default.yaml`

## 技术栈

Python 3.12、FastAPI、uvicorn、Pydantic v2、PyYAML、ffmpeg/ffprobe、ClearerVoice、FunASR、PyTorch（CUDA 13.2）、vLLM 0.35.0（Windows 社区 wheel；任务选项 `asr_engine=moss` 时按需启动，补识别后释放显存，见[手动启动 vLLM](installation.md#手动启动-vllm)与[MOSS 设计文档](design/06-moss-asr.md)）；前端 Vue 3 + Vite + TypeScript。

## 目录结构

```text
AIVlogVoice/
├── backend/
│   ├── main.py                 FastAPI 入口（lifespan 启动 worker、路由、静态托管 frontend/dist）
│   ├── config.py               配置加载（YAML + 环境变量）与模型缓存路径
│   ├── api/                    任务、片段、说话人、时间轴和操作状态接口
│   ├── services/               workspace.py / task_queue.py / progress.py / export.py / repartition.py / cleanup.py / speakers.py
│   ├── pipeline/               preprocess.py / models.py / enhance.py / super_resolution.py / asr.py /
│   │                           speaker_cluster.py / contiguity.py / boundary_refine.py / loudness.py /
│   │                           splitter.py / reprocess.py / timeline.py / offsets.py / main_runner.py /
│   │                           ffmpeg_utils.py / errors.py
│   ├── processor/             主任务、单片段重处理和批量时间轴操作
│   └── models/schemas.py       数据模型与 SCHEMA_VERSION
├── frontend/                   Vue 3 + Vite + TS SPA（src/views、src/components、src/api、src/composables、src/utils）
├── configs/default.yaml        默认配置（模型 profile、阈值、编码参数）
├── tests/                      pytest 测试（默认假模型模式）
├── docs/
│   ├── requirements/           原始需求（只读）
│   ├── design/                 详细设计（00–06）
│   └── discussion/             历史讨论（不作为开发依据）
├── ai_read_this.md             项目入口文档（开工前必读）
└── pyproject.toml
```

## 工作区产物示例

```text
data/workspaces/<task_id>/
  task.json            # 任务元信息、状态、最近事件
  original/<file>     # 原始上传文件（只读）
  work/
    audio_original_16k.wav / audio_enhanced.wav / asr_raw.json
    preprocess.json / manifest.json
  output/
    speakers/<speaker_id>/<segment_id>.mp3   # 48 kHz（说话人片段）
    non_speech/<segment_id>.mp3              # 16 kHz（无说话人片段）
  result.json          # 单一事实来源（segments/speakers/pipeline_config/timeline_notes）
  progress.json        # 当前进度与最近错误
  operations/<op_id>.json
  exports/export_<YYYYMMDD_HHMMSS>.json
  exports/review_<uuid>.zip  # 已通过的 MP3 和 transcript.txt
```

## 运行限制

- 后处理使用 CPU 线程池和 GPU 动态分批。FRCRN 降噪最多 8 段，MossFormer2 超分最多 4 段，超分只合并梅尔帧数一致的片段。批量失败时自动减半重试。逐段断点保存在任务的 `work/split_checkpoints` 中，重试时会检查已有 MP3 并恢复响度统计。旧版没有断点的输出无法直接复用。
- 演示级安全：无登录/限流，路径校验与上传大小/磁盘阈值保护，默认仅本机监听

## 设计文档

- [项目入口（开工前必读）](../ai_read_this.md)
- [总览与架构](design/00-overview.md)
- [音频处理管线](design/01-audio-pipeline.md)
- [后端框架、配置、API 契约](design/02-backend-framework.md)
- [前端设计](design/03-frontend.md)
- [数据模型与导出 JSON 契约](design/04-data-model-and-export.md)
- [部署、环境与测试](design/05-deployment-and-testing.md)
- [MOSS 识别与 vLLM 服务](design/06-moss-asr.md)
