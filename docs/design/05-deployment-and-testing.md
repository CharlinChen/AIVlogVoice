# 05 部署、环境与验证

## 1. 环境与依赖

| 组件 | 要求 | 备注 |
|---|---|---|
| OS | Windows 11（开发/演示机，RTX 4060 Laptop 8GB）；Linux 亦可 | 后端代码不依赖平台特性 |
| Python | 3.12（已有 `.venv`） | `pip install -e .` 或 `uv` |
| ffmpeg / ffprobe | 系统 PATH（已验证 ffmpeg 8.1.1 存在） | 子进程调用；配置 `ffmpeg.bin`/`ffprobe.bin` 可覆盖 |
| GPU | CUDA 可用；演示机 8GB 显存 | 模型显存合计可能超 8GB 时按阶段加载/释放（见 01 §11） |
| Node.js | ≥18 + pnpm/npm（前端构建） | 生产可由 FastAPI 托管 `frontend/dist` 静态文件 |
| ClearerVoice | `pip install clearvoice` | 模型首次运行自动下载到缓存目录 |
| FunASR | `pip install funasr modelscope` | 同上 |
| vLLM（可选） | `vllm 0.35.0`（Windows 社区 wheel `SystemPanic/vllm-windows` cp312 + CUDA 13.2） | 用于 MOSS-Transcribe-Diarize 加速；`asr_engine=moss` 任务使用，见 §1.2、`06-moss-asr.md` §3 |

`pyproject.toml` 依赖（与参考仓库声明一致，已锁定版本；传统管线与 vLLM 共用同一 `.venv`）：

```toml
dependencies = [
  "fastapi==0.168.3", "uvicorn[standard]==0.58.0", "pydantic==2.14.4",
  "python-multipart==0.0.37", "pyyaml==6.0.5",
  "clearvoice==0.1.2", "funasr==1.4.29", "modelscope==1.40.3",
  "torch==2.14.1", "torchaudio==2.11.1", "transformers==5.25.1",
  "numpy==1.26.4", "soundfile==0.12.1",
]
[project.optional-dependencies]
dev = ["pytest==9.2.0", "httpx==0.29.0"]
```

版本依据：ClearerVoice-Studio `clearvoice/pyproject.toml`（`torch>=2.0.1`, `torchaudio>=2.0.2`, `numpy>=1.24.3,<2.0`, `librosa==0.10.2.post1`, `soundfile==0.12.1`）、FunASR `funasr/version.txt` = 1.4.29、vLLM 0.35.0 Windows wheel 元数据（`torch==2.14.1+cu132`、`torchaudio==2.11.1+cu132`、`torchvision==0.29.2+cu132`、`transformers<5.26.0,>=5.16.1`）。GPU 版 torch 从 `https://download.pytorch.org/whl/cu132` 安装（本机驱动 617.71 / CUDA 13.4 已实测可用）。`transformers` 被 vLLM 的 `<5.26` 上限钉到 `5.25.1`。安装命令（含 `constraints.txt` 与 `overrides.txt`）见 [安装指南](../installation.md#安装)。

模型缓存：`storage.model_cache_dir`（默认 `./data/models`）下 `clearvoice/checkpoints/<模型名>`、`modelscope/`、`moss-transcribe-diarize/`（vLLM 用的 MOSS 权重）；HuggingFace 不可直连时设置 `HF_ENDPOINT=https://hf-mirror.com`。

### 1.2 vLLM（MOSS-Transcribe-Diarize）与 Windows 注意事项

vLLM 0.35.0 内置 `MossTranscribeDiarizeForConditionalGeneration`（`vllm/model_executor/models/moss_transcribe_diarize.py`），以 OpenAI 兼容 `/v1/audio/transcriptions` 提供转写（`response_format=diarized_json` 返回带 `start/end/speaker/text` 的 `segments`）。主流程接入方式（MOSS-ASR 方案、vLLM 服务生命周期）见 `06-moss-asr.md`；启动命令与实测数据见[手动启动 vLLM](../installation.md#手动启动-vllm)。

Windows / 8GB 显存要点（完整列表见 [环境排障](../installation.md#环境排障)）：

- 官方 vLLM 不支持原生 Windows，用社区 wheel（`SystemPanic/vllm-windows`）；启动需 `PYTHONUTF8=1`（控制台 GBK 编码问题）与 `VLLM_CUDART_SO_PATH`（指向 `cudart64_13.dll`）。
- MOSS 实现的显存 profiling 用 `MAX_AUDIO_DURATION_S = 90*60` 的虚拟音频；8GB 显存下 KV cache 预算为负导致启动失败。启动参数加 `--limit-mm-per-prompt '{"audio":{"count":1,"length":160000}}'` 限制 profiling 虚拟音频长度（不改 `site-packages`）。
- `opencv-python-headless` 与 `fastapi` 需用 `--overrides` 偏离 vLLM 元数据声明以兼容传统管线（`numpy==1.26.4`、FastAPI 0.168.3），实测可用；`uv pip check` 报这两条不一致属预期。
- 模型/数据实测结论：降噪（FRCRN_SE_16K）对 MOSS 是拖累（错听变多、diarization 变差），MOSS 应喂原始音频；5 分钟片段 vLLM ~8~10s vs Transformers ~62s（约 7 倍）。

### 1.1 环境变量

| 变量 | 说明 |
|---|---|
| `AIVLOG_CONFIG` | 配置文件路径（默认 `configs/default.yaml`） |
| `AIVLOG_DATA_DIR` | 数据根目录（覆盖配置） |
| `AIVLOG_FAKE_MODELS=1` | 使用假模型执行 pipeline（联调/测试，无 GPU 可用） |
| `AIVLOG_LOG_LEVEL` | 日志级别（默认 INFO，DEBUG 输出分块/阶段细节） |
| `MODELSCOPE_CACHE` | FunASR 模型缓存（默认 `<model_cache_dir>/modelscope`，已设置时优先） |
| `HF_HOME` / `HF_HUB_CACHE` | HuggingFace 缓存（默认 `<model_cache_dir>/huggingface`） |
| `HF_ENDPOINT` | HuggingFace 镜像（如 `https://hf-mirror.com`） |

## 2. 演示安全（无需登录）

| 项 | 措施 |
|---|---|
| 网络暴露 | 默认 `host: 127.0.0.1`；演示局域网访问时改 `0.0.0.0` 并在文档声明“无鉴权，仅内网演示” |
| 路径穿越 | `Workspace.resolve()` 强制 realpath 位于工作区根内；`task_id/segment_id/speaker_id/导出文件名` 正则白名单 |
| 上传 | `max_upload_mb` 限制（默认 8GB）；流式写盘避免内存占用；文件名 basename 清洗；不执行用户内容 |
| 磁盘 | 上传前检查 `disk_min_free_gb`；`DELETE /api/tasks` 清理工作区（`shutil.rmtree` 前确认在 workspaces 根下） |
| 导出/播放 | 只读工作区内已生成文件；不支持任意文件浏览 |
| 静态前端 | FastAPI 只托管 `frontend/dist`；SPA fallback 仅对非 `/api` 路径 |
| 模型输入 | ffmpeg 参数数组传递（不经 shell），路径来自受控工作区 |

不实现：CSRF、会话、限流（单用户演示）。

## 3. 部署与启动

### 3.1 开发

```bash
# 后端
.venv/Scripts/python -m uvicorn backend.main:app --reload --port 28736
# 前端
cd frontend && npm run dev   # Vite 28738，proxy /api -> 127.0.0.1:28736
```

### 3.2 单进程演示部署

```bash
cd frontend && npm run build          # 生成 frontend/dist
.venv/Scripts/python -m uvicorn backend.main:app --host 127.0.0.1 --port 28736
# 浏览器打开 http://127.0.0.1:28736
```

- 启动流程：加载配置 → 创建 data 目录 → 修复 interrupted 状态 → 启动 worker 线程 → 提供 API 与静态文件。
- 首次任务会下载模型与初始化，首任务额外耗时需在进度 `message` 中提示“加载模型中…”。

### 3.3 目录初始化

```text
data/                 # 运行期生成，可加入 .gitignore
  workspaces/
  tmp/
  logs/
  models_cache/       # 可选：通过环境变量指定 HF/modelscope 缓存到此处
configs/default.yaml  # 入库
```

## 4. 测试与验证计划

### 4.1 单元测试（pytest）

| 模块 | 用例 |
|---|---|
| `offsets` | 重叠区去重、偏移加回、长度对齐（含异常长度） |
| `asr.normalize` | `text`/`sentence` 兼容、ms 单位、非法段过滤、speaker 映射 |
| `contiguity` | 首尾补齐、gap 阈值、最短 non_speech、低置信标注、不变量（无重叠/无空洞/升序） |
| `loudness` | 静音跳过、增益上下限、峰值限幅计算 |
| `splitter` | 目录映射（speaker/null/非语音）、文件名、MP3 编码参数、时长校验 |
| `workspace` | 原子写、路径穿越拒绝、任务删除 |
| `task_queue` | 优先级、状态机、重启 interrupted、retry |
| `api` | TestClient：上传创建任务、列表、详情、PATCH 片段、reprocess 409/202、导出内容与规则、Range 播放 |
| `export` | 字段契约、含全部片段、basename 规则 |
| `reprocess` | 边界校验、失败不改原数据、成功后回写与文件替换 |

测试用 `AIVLOG_FAKE_MODELS=1` 与小型合成音频（ffmpeg 生成正弦/静音/噪声 wav），不依赖 GPU。

当前实现已覆盖的测试文件（`tests/`，67 项全部通过）：`test_offsets.py`、`test_contiguity.py`（含 normalize）、`test_loudness.py`、`test_export.py`、`test_workspace.py`、`test_speaker_cluster.py`（分块聚类）、`test_boundary_refine.py`（句内拆句 + 边界吸附）、`test_api.py`（上传/管线/列表/详情/播放 Range/PATCH 与文件移动/重处理/边界修改连续性/导出/删除/重试/路径穿越/说话人管理）、`test_moss.py`（任务选项 `enhance`/`asr_engine`、MOSS 分块/参考音频凑整/说话人映射/跨块合并、假模型 MOSS 全流程）。前端以 `npm run build`（`vue-tsc` + `vite`）校验类型与打包。

实现补充说明（与设计 §4 相关）：
- `AIVLOG_FAKE_MODELS=1` 的假模型：增强/超分为音频拷贝或重采样，ASR 生成周期性确定性 `sentence_info`（含两个说话人与间隙），VAD 返回该周期语音区间；模型缓存命中路径仍走真实 `ModelCache` 接口。
- 启动时 `models.release_all()` 在 lifespan 结束时清理缓存并释放 CUDA 显存；`ModelCache` 在真实模式下对 ClearerVoice 与 FunASR 模型做 LRU 淘汰（默认各保留 2 个）。
- 前端出图/样式为轻量手写 CSS（无 UI 库），符合 03 文档；筛选状态写入 URL query `?speaker=`。

### 4.2 真实模型验证（对照参考方案 §7）

准备样本：安静室内单人、室外噪声、风噪/交通、背景音乐、两人轮流、三人以上、短句打断、重叠说话（30~50 段，30s~数分钟），按参考方案 §7 记录 CER、说话人分离、时间轴偏差、增强前后主观听感、耗时/显存。

验证项目：
1. 原始 16k → FunASR，确认 `sentence_info` 文本/起止/spk 可用。
2. 增强（FRCRN_SE_16K）→ FunASR，对比原始；再测 MossFormer2_SE_48K 路线。
3. 超分模型（配置名按安装版本实际可用模型确认）对 16k 片段/全量音频输出 48k，确认时长对齐与听感。
4. 长音频 2h+ 端到端：总耗时、显存峰值（nvidia-smi 采样）、进度更新、最终片段连续性、文件数量/大小。

### 4.3 验收对照（需求 → 验证方式）

| 需求 | 验证 |
|---|---|
| 上传/工作区/进度 | API 测试 + 前端手工：上传后出现任务与进度条，工作区目录结构正确 |
| 降噪/增强/ASR | 真实样本：结果文本合理，enhance 产物存在，`pipeline_config` 正确 |
| 时间轴+说话人 ID | 抽查 result.json 起止与 spk；连续性不变量测试 |
| 多片段 MP3 分说话人文件夹、音量自适应 | 检查 output 目录；对比片段响度（ebur128 测量前后接近 target）；低音量片段增益 > 0 |
| 低置信/无人声片段连续 | contiguity 测试 + 前端列表首尾覆盖到 duration |
| 列表/筛选/播放 | 前端手工 + e2e（可选 Playwright） |
| 编辑说话人/文本、原始片段重处理、回写 | API 测试 + 手工：修改后刷新持久；重处理生成新文本/mp3 且其他片段不变；说话人沿用 |
| 导出 JSON | 下载文件检查字段（speaker_id、text、audio_file）与片段数 |
| 无需登录、安全 | 路径穿越测试（`../` 参数返回 400/404）；上传超限 413 |

### 4.4 冒烟流程（演示前）

1. 启动服务，打开 `/`
2. 上传 5~10 分钟测试音频，观察进度条走完
3. 进入工作区：筛选说话人、播放若干片段、断网/刷新保持
4. 编辑某片段文本并保存；进入另一片段点重处理并等完成
5. 导出 JSON 并核对
6. 重启服务，确认已完成任务仍可打开，未完成任务显示 interrupted 且可重试

## 5. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 8GB 显存下多模型切换 OOM | 按阶段加载/释放 + `torch.cuda.empty_cache()`；`batch_size_s`、`chunk_ms` 可调；显存不足时报错信息清晰 |
| 超分模型名称/接口随版本变化 | 模型名/任务名配置化；启动时校验配置并在缺失时降级 `sr_skipped` |
| FunASR 长音频耗时高 | 分块 + 进度；`batch_size_s` 调优 |
| 2h 音频产生数千片段与文件 | `max_segments` 保护 + 虚拟滚动 + 切分并发 |
| 编辑重处理后时间/文本与邻段不一致 | 边界修改只限原片段内或重跑连续性修补；默认不改边界 |
| 浏览器缓存旧 mp3 | `audio_url` 带 `file_rev` 版本参数 |
