# AIVlogVoice

本地部署、单用户（无需登录）的 Vlog 音频处理 Web 工具：上传音频后自动完成降噪/人声增强、ASR（含匿名说话人聚类与句子级时间轴）、时间轴连续化、逐片段切分与升采样、响度归一、MP3 编码，并在前端按时间顺序展示全部片段，支持编辑与导出。

## 功能

- **上传即处理**：任意 ffmpeg 可读音频（wav/mp3/m4a/aac/flac/ogg 等），每条音频生成独立工作区 `data/workspaces/<task_id>/`
- **音频管线**
  - `preprocess`：ffprobe 读取时长/采样率/声道，生成 16 kHz 单声道 WAV（原始文件只读）
  - `enhance`：ClearerVoice `FRCRN_SE_16K` 降噪/人声增强（分块 + 交叉淡入淡出，可配置/可关闭）
  - `asr`：FunASR `paraformer-zh` + `fsmn-vad` + `ct-punc` + `cam++` 聚类，句子级时间轴；长音频采用分块谱聚类 + 抽样二次聚类（修复 FunASR 在大 embedding 数下的 UMAP 聚类塌缩）
  - `contiguity`：句内大静音拆分、连续时间轴补齐（`low_confidence` / `non_speech` 填充段）、共享边界能量谷底吸附
  - `split`：从 16 kHz 增强音频切出片段；**仅说话人片段**逐片段 `MossFormer2_SR_48K` 升采样 16k→48k，非说话人片段保持 16k；逐片段响度归一（目标 -16 LUFS + 限幅）；MP3 编码（`libmp3lame -q:a 4`，DVD 质量）落盘到 `output/speakers/<speaker_id>/` 或 `output/non_speech/`
  - `finalize`：写 `result.json`（单一事实来源，schema_version=1）
- **前端**（Vue 3 + Vite + TypeScript，三条路由）
  - `/` 上传 / 任务列表（进度条、重试、删除）
  - `/tasks/:taskId` 工作区纵向片段列表（播放、时间轴点、说话人标签、ASR 文本；按说话人/低置信筛选；编辑入口；导出 JSON）
  - `/tasks/:taskId/segments/:segmentId` 片段编辑页（改文本/说话人；微调起止时间后从原始录音重处理，仅说话人片段降噪、不重跑说话人聚类、失败回滚）
- **导出 JSON**：按时间顺序包含全部片段（`segment_id`、`start_ms`/`end_ms`、`speaker_id`、`speaker_display_name`、`text`、`kind`、`audio_file`），不打包音频
- **可配置**：模型 profile、阈值、编码参数、边界精修参数均在 `configs/default.yaml`

## 技术栈

Python 3.12、FastAPI、uvicorn、Pydantic v2、PyYAML、ffmpeg/ffprobe、ClearerVoice、FunASR、PyTorch（CUDA）；前端 Vue 3 + Vite + TypeScript。

## 目录结构

```text
AIVlogVoice/
├── backend/
│   ├── main.py                 FastAPI 入口（lifespan 启动 worker、路由、静态托管 frontend/dist）
│   ├── config.py               配置加载（YAML + 环境变量）与模型缓存路径
│   ├── api/                    deps.py / tasks.py / segments.py / speakers.py / operations.py
│   ├── services/               workspace.py / task_queue.py / progress.py / export.py / cleanup.py / speakers.py
│   ├── pipeline/               preprocess.py / models.py / enhance.py / super_resolution.py / asr.py /
│   │                           speaker_cluster.py / contiguity.py / boundary_refine.py / loudness.py /
│   │                           splitter.py / reprocess.py / offsets.py / main_runner.py /
│   │                           ffmpeg_utils.py / errors.py
│   ├── processor/worker.py     job 分发（MainJob / SegmentReprocessJob）
│   └── models/schemas.py       数据模型与 SCHEMA_VERSION
├── frontend/                   Vue 3 + Vite + TS SPA（src/views、src/components、src/api、src/composables、src/utils）
├── configs/default.yaml        默认配置（模型 profile、阈值、编码参数）
├── tests/                      pytest 测试（默认假模型模式）
├── docs/
│   ├── requirements/           原始需求（只读）
│   ├── design/                 详细设计（00~05）
│   └── discussion/             历史讨论（不作为开发依据）
├── ai_read_this.md             项目入口文档（开工前必读）
└── pyproject.toml
```

## 环境要求

- Python 3.12（本项目使用 `.venv`）
- ffmpeg / ffprobe 在 PATH（`ffmpeg.bin` / `ffmpeg.ffprobe_bin` 可配置）
- Node.js ≥ 18（构建前端）
- NVIDIA GPU + CUDA（默认 `asr.device: cuda:0`；无 GPU 可用 `lightweight` profile 并把 device 改 `cpu`，或 `AIVLOG_FAKE_MODELS=1` 联调）

### 模型下载

模型**不需要手动下载**：首次运行任务时，`backend/pipeline/models.py` 的 `ModelCache` 会按需自动拉取到 `data/models/`（`storage.model_cache_dir`）。来源与仓库如下：

| 模型（配置名） | 配置位置 | 来源仓库 | 缓存目录 |
|---|---|---|---|
| `FRCRN_SE_16K`（降噪/增强） | `profiles.<name>.enhance.model` | HuggingFace `alibabasglab/FRCRN_SE_16K`（`snapshot_download`） | `data/models/clearvoice/checkpoints/FRCRN_SE_16K/` |
| `MossFormer2_SR_48K`（升采样 16k→48k） | `profiles.<name>.sr.model` | HuggingFace `alibabasglab/MossFormer2_SR_48K` | `data/models/clearvoice/checkpoints/MossFormer2_SR_48K/` |
| `paraformer-zh`（ASR） | `profiles.<name>.asr.model` | ModelScope `iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` | `data/models/modelscope/models/iic--speech_seaco_paraformer_large_.../snapshots/master` |
| `fsmn-vad`（VAD） | `profiles.<name>.asr.vad_model` | ModelScope `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` | 同上（`modelscope/models/`） |
| `ct-punc`（标点） | `profiles.<name>.asr.punc_model` | ModelScope `iic/punc_ct-transformer_cn-en-common-vocab471067-large` | 同上 |
| `cam++`（说话人特征） | `profiles.<name>.asr.spk_model` | ModelScope `iic/speech_campplus_sv_zh-cn_16k-common` | 同上 |

说明：
- 首次真正执行任务（非 `AIVLOG_FAKE_MODELS=1`）时按需自动下载；模型在 worker 线程内懒加载，第一次任务会额外耗时。
- ClearerVoice 模型走 HuggingFace（`huggingface_hub.snapshot_download`，`repo_id=f"alibabasglab/{model_name}"`）。若本机 `huggingface.co` 不可直连，启动前设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`（或 Windows PowerShell `$env:HF_ENDPOINT="https://hf-mirror.com"`），代码会把 checkpoint 落到 `data/models/clearvoice/checkpoints/<模型名>/`。
- FunASR 模型默认走 ModelScope（`AutoModel(..., hub="ms")`，`modelscope` 自动下载）；缓存由 `MODELSCOPE_CACHE` 控制，默认 `<model_cache_dir>/modelscope`（即 `data/models/modelscope`）。如需改用 HuggingFace 对应仓库，可在 `AutoModel` 传 `hub="hf"`（本项目默认 `ms`，不要求）。
- 手动预置模型的两种方式：
  1. 直接按上表把文件放到缓存目录（ClearerVoice 需要 `last_best_checkpoint` 及其中列出的 `.pt` 权重；FunASR 需要 `snapshots/master` 下的 `config.yaml`/`model.pt` 等文件）；
  2. 或预下载后通过环境变量指向：`MODELSCOPE_CACHE=/path/to/modelscope`、`HF_HOME=/path/to/huggingface`（`HF_HUB_CACHE` 同理）；`storage.model_cache_dir` 可改 ClearerVoice 根目录。
- 代理/网络：`HF_ENDPOINT=https://hf-mirror.com` 仅影响 HuggingFace；ModelScope 直连即可。首次下载总量约 4.4 GB（FRCRN 154 MB + SR 2.1 GB + paraformer 953 MB + punc 1.2 GB + cam++ 28 MB + vad 4 MB），请预留磁盘空间。

## 安装

依赖用 `uv` 管理（GPU 版 torch 从 PyTorch cu128 源安装）：

```bash
# 1) PyTorch CUDA 12.8（Torch 2.11.0 / TorchAudio 2.11.0 / TorchVision 0.26.0）
uv pip install --python .venv/Scripts/python.exe \
  "torch==2.11.0+cu128" "torchaudio==2.11.0+cu128" "torchvision==0.26.0+cu128" \
  --index-url https://download.pytorch.org/whl/cu128

# 2) 项目依赖（clearvoice / funasr / modelscope / fastapi 等，约束 numpy==1.26.4）
printf 'numpy==1.26.4\n' > /tmp/aivlog_constraints.txt
uv pip install --python .venv/Scripts/python.exe -c /tmp/aivlog_constraints.txt -e .

# 3) 前端依赖
cd frontend && npm install
```

说明：
- ClearerVoice 要求 `numpy<2`，因此约束 `numpy==1.26.4`。
- 模型下载与缓存路径见上文「模型下载」一节；环境变量说明见「配置」与 `docs/design/05-deployment-and-testing.md` §1.1。

## 配置

主配置：`configs/default.yaml`（完整字段与含义见 `docs/design/02-backend-framework.md` §2）。常用项：

| 键 | 默认 | 说明 |
|---|---|---|
| `model_profile` | `default` | 选择 `profiles` 下的 profile；`lightweight` 为无增强/无超分/CPU 的示例 |
| `profiles.<name>.enhance.model` | `FRCRN_SE_16K` | ClearerVoice 增强模型（16k） |
| `profiles.<name>.sr.model` / `sr.enabled` | `MossFormer2_SR_48K` / `true` | 输出阶段逐片段升采样（仅说话人片段） |
| `profiles.<name>.asr.*` | `paraformer-zh` + `fsmn-vad` + `ct-punc` + `cam++` | FunASR 组件、`input_source: enhanced|original`、`low_confidence_threshold`；`spk_chunk_size: 2048`、`spk_cluster_samples: 10` 为长音频分块聚类参数 |
| `pipeline.bridge_gap_ms` | `800` | 相邻句子间隙 < 该值桥接为连续片段，≥ 该值生成填充段 |
| `pipeline.sentence_split_gap_ms` | `1000` | 句内 token 间隔跨 VAD 静音间隙且 ≥ 该值时拆句 |
| `pipeline.boundary_refine_*` | `enabled: true` / `max_shift_ms: 350` / `min_depth_db: 6.0` / `min_segment_ms: 120` | 共享边界向声学谷底吸附 |
| `loudness.*` | `target_lufs: -16` 等 | 逐片段响度归一 |
| `encode.*` | `libmp3lame` / `lame_q: 4` / `sample_rate: 48000` | MP3 编码（非说话人片段以 16k 编码） |
| `split.source` | `enhanced` | 切分源：`enhanced`（16k 增强音频）或 `original` |
| `reprocess.*` | `max_segment_ms: 60000` / `max_expand_ms: 5000` | 片段重处理边界限制 |
| `server.max_upload_mb` / `disk_min_free_gb` | `8192` / `20` | 上传大小上限与磁盘剩余阈值 |

环境变量：

| 变量 | 说明 |
|---|---|
| `AIVLOG_CONFIG` | 配置文件路径（默认 `configs/default.yaml`） |
| `AIVLOG_DATA_DIR` | 数据根目录（覆盖 `storage.data_dir`；各子目录随之平移，模型缓存仍默认 `data/models`） |
| `AIVLOG_FAKE_MODELS=1` | 假模型模式（联调/测试，无需 GPU 与模型下载） |
| `AIVLOG_LOG_LEVEL` | 日志级别（默认 `INFO`，`DEBUG` 输出分块/阶段细节） |
| `HF_ENDPOINT` | HuggingFace 镜像（如 `https://hf-mirror.com`） |
| `MODELSCOPE_CACHE` / `HF_HOME` / `HF_HUB_CACHE` | 覆盖模型缓存目录（默认由 `storage.model_cache_dir` 推导） |

## 运行

```bash
# 开发：后端
.venv/Scripts/python -m uvicorn backend.main:app --reload --port 8000
# 开发：前端（Vite 5173，/api 代理到 127.0.0.1:8000）
cd frontend && npm run dev

# 构建前端 + 单进程演示部署（FastAPI 直接托管 frontend/dist）
cd frontend && npm run build
cd .. && .venv/Scripts/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000/

# 无 GPU/模型联调（假模型）
AIVLOG_FAKE_MODELS=1 .venv/Scripts/python -m uvicorn backend.main:app --port 8000
```

- 默认只绑定 `127.0.0.1`（无鉴权、单用户演示用）；局域网演示自行改 `--host`。
- 服务重启时，未完成的 `queued/running` 任务会被标为 `interrupted`，可在前端或 `POST /api/tasks/{id}/retry` 重试。

## 测试

```bash
.venv/Scripts/python -m pytest tests/ -q
```

共 53 项（假模型 `AIVLOG_FAKE_MODELS=1`，无需 GPU/模型），覆盖 offsets、contiguity/normalize、loudness、export、workspace、speaker_cluster、boundary_refine、API 全流程（上传/管线/Range 播放/PATCH 移动文件/重处理成功与失败回滚/边界修改连续性/导出/删除/重试/队列满/路径穿越/说话人管理）。前端类型与构建检查：`cd frontend && npm run build`。

## 使用流程

1. 打开 `/`，拖入或选择音频上传；任务自动加入队列并显示阶段进度
2. 处理完成后点「进入」进入工作区：纵向列表展示全部片段（按时间连续覆盖 `[0, 音频时长]`），每行包含播放按钮、时间轴点/范围、说话人 ID、ASR 文本、编辑按钮
3. 顶部可按说话人 / 未知无语音 / 低置信筛选；点击说话人标签也可筛选
4. 点「编辑」进入独立编辑页：可改说话人 ID（含新建）、ASR 文本并保存；也可微调起止时间后「从原始录音重新处理」（不重跑说话人聚类，沿用原 `speaker_id`，失败保持原片段不变）
5. 顶部「导出 JSON」生成 `exports/export_<时间戳>.json` 并下载

## API 概览

统一前缀 `/api`，错误格式 `{ "error": { "code", "message", "detail" } }`。完整契约见 `docs/design/02-backend-framework.md` §6。

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/tasks` | multipart `file` 上传并建任务 → 201 `{task_id, status, filename}` |
| GET | `/api/tasks` | 任务列表（按创建时间倒序，含进度） |
| GET | `/api/tasks/{id}` | 任务详情（状态、阶段、进度、operations） |
| DELETE | `/api/tasks/{id}` | 删除工作区（queued/running 或有运行中 operation 时 409） |
| POST | `/api/tasks/{id}/retry` | 重试 failed/interrupted 任务 → 202 |
| GET | `/api/tasks/{id}/result` | 读取 result（每段附 `audio_url`） |
| GET | `/api/tasks/{id}/segments/{seg}` | 单片段（含 speakers、audio_url） |
| PATCH | `/api/tasks/{id}/segments/{seg}` | 编辑 `text` / `speaker_id`（移动 mp3 目录） |
| POST | `/api/tasks/{id}/segments/{seg}/reprocess` | 从原始片段重处理 → 202 `{op_id}` |
| GET | `/api/tasks/{id}/segments/{seg}/audio` | 播放片段 MP3（支持 Range） |
| GET | `/api/operations/{op_id}` | 重处理操作状态/结果 |
| GET/POST | `/api/tasks/{id}/speakers` | 说话人列表 / 新建 |
| PATCH | `/api/tasks/{id}/speakers/{speaker_id}` | 修改显示名 |
| POST | `/api/tasks/{id}/export` | 导出 JSON → 201 `{filename, download_url, segment_count}` |
| GET | `/api/tasks/{id}/exports/{filename}` | 下载导出文件 |
| GET | `/api/config` | 前端可用的配置子集（profile、阈值、limits） |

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
```

## 已知限制

- 说话人 ID 为当前任务内的匿名聚类编号（`speaker_N`），不跨任务识别身份；重叠说话、短句、音色相近时仍可能错分
- `fsmn-vad` 在长录音上的语音区间较粗，间隙填充段（`low_confidence`）可能偏多；可用 `pipeline.bridge_gap_ms` 调整桥接阈值
- 输出阶段逐片段超分需要逐段调用 `MossFormer2_SR_48K`（单 GPU 串行），片段多时耗时较长；`sr.enabled=false` 可退回纯 ffmpeg 切分编码
- 文本编辑不自动修正 `kind`（`speech`/`low_confidence` 的切换由 PATCH 规则处理）
- 演示级安全：无登录/限流，路径校验与上传大小/磁盘阈值保护，默认仅本机监听

## 文档

- `ai_read_this.md`：项目入口（开工前必读）
- `docs/design/00-overview.md`：总览与架构
- `docs/design/01-audio-pipeline.md`：音频处理管线
- `docs/design/02-backend-framework.md`：后端框架、配置、API 契约
- `docs/design/03-frontend.md`：前端设计
- `docs/design/04-data-model-and-export.md`：数据模型与导出 JSON 契约
- `docs/design/05-deployment-and-testing.md`：部署、环境与测试
