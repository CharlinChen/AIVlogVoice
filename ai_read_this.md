# ai_read_this.md

> 每次开始编码/实现类任务前先读本文件；它是对接手的唯一入口，记录项目定位、文档权威层级、当前进度与不可破的约定。文档之间有冲突时按第 2 节裁决。

## 1. 项目简介

AIVlogVoice 是一个本地部署、单用户（无需登录）的 Vlog 音频处理 Web 工具：

- 上传音频（可达 2 小时以上），每条音频自动生成一个独立工作区，原始文件与过程文件均存于后端文件夹
- 自动执行：降噪/人声增强（ClearerVoice，16k）→ ASR（FunASR：VAD + Paraformer + CT-Punc + CAM++ 匿名说话人聚类，句子级时间轴，16k）→ 时间轴连续化（句内大静音拆分、补齐无语音/低置信片段、边界声学吸附）→ 片段切分 + 逐片段升采样（16k→48k，MossFormer2_SR_48K）+ 响度归一 + MP3 编码（DVD 质量，48k，分说话人目录）
- 前端纵向展示全部片段（时间顺序，含低置信/疑似无人声片段），可按说话人筛选；行内包含播放按钮、时间轴点、说话人 ID、ASR 文本
- 片段可手动编辑说话人 ID 与 ASR 文本；可切取降噪前的原始片段单独重跑降噪+ASR（独立编辑页面），保存回写存储
- 全部检查完可导出 JSON（说话人 ID、ASR 文本、片段音频文件名）

不在范围内：用户登录/多租户、跨任务说话人身份关联、实时流式处理、逐字对齐、背景音乐分离默认步骤。

## 2. 文档权威层级

```
docs/requirements/原始需求.md    （需求，只读）        ← 最高
docs/design/*.md                 （详细设计）
docs/discussion/*.md             （历史讨论，不作为开发依据）
```

- `requirements/` 为外部给定原始需求，只读不改。
- `discussion/` 是历史过程产物，**不得作为开发依据**。
- 改设计后必须同步修改 `docs/design/` 对应文档，保持代码与设计一致。
- 设计文档不写「变更 / 新增」之类历史措辞——交付物只有最终代码与最终设计。
- 原始需求与讨论参考方案：`docs/requirements/原始需求.md`、`docs/discussion/vlog_audio_processing_solution.md`（技术选型出处）。

## 3. 已确认决策（需求方 2026-12-20 确认）

| # | 问题 | 决策 |
|---|---|---|
| 1 | “超分”语义 | 响度归一 + 频谱超分**都要** |
| 2 | 导出格式 | JSON |
| 3 | MP3 编码 | DVD 质量：`libmp3lame -q:a 4`，48 kHz |
| 4 | 编辑重处理 | 从原始录音截取片段，按编辑页所选的预处理、后处理和 ASR 方案重新生成音频和文本，沿用原 `speaker_id`。工作区可按 100 ms 借用相邻无语音，边界与结果在重处理成功时一起保存 |
| 5 | 前端形态 | 纵向列表，无横向时间轴轨道 |
| 6 | 增强/超分模型 | 可配置（`configs/default.yaml` 的 profiles） |
| 7 | 队列/存储 | 内存队列 + 每任务文件工作区，可接受；重启后未完成任务标 `interrupted` 可重试 |

## 4. 当前状态

- 后处理见设计 01 §9.3。主任务补识别结束后释放本工作区管理的 vLLM。降噪和超分共享单一 GPU 执行线程，CPU 线程池负责切片和编码，逐段记录断点。

- Windows 双击 `start.bat` 启动。已有 `data/processing-preview/workspaces` 且无显式配置或数据目录时使用 28737，详见[运行说明](docs/installation.md#运行)。启动器会重试上次退出时仍在运行或排队且本次判定中断的任务。
- MOSS 补识别逐段放大降噪后合并为最长 5 分钟的正文，整数秒起始，至少 1 秒静音。支持按批复用响应和兼容旧版逐段断点，详见设计 06 §2.7。
- 片段编辑重处理与分段优化中的 MOSS 识别使用普通转写 JSON，从 `text` 读取识别结果，详见设计 06 §4。

- 上传页默认预处理只勾降噪增强，后处理全选。按 06 §1 逐项继承，主流程、手动重处理均使用任务保存的处理选项，MOSS 未识别片段固定补跑。

- MOSS 主流程在首轮连续化后对至少 500 ms 的无说话人片段从原音放大、降噪、补识别一次，沿用参考池，成功的语音从增强音频切取。配置见 `moss.recovery`，流程见 06 §2.7。

**第一版已实现（后端 + 前端 + 测试 + 真实模型 GPU 端到端验证通过）。**

- 依赖已装入 `.venv`（**单一合并环境**，传统管线与 vLLM 共用）：`torch==2.14.1+cu132`、`torchaudio==2.11.1+cu132`、`torchvision==0.29.2+cu132`、`transformers==5.25.1`、`numpy==1.26.4`、`clearvoice==0.1.2`、`funasr==1.4.29`、`modelscope==1.40.3`、`fastapi==0.168.3`、`vllm==0.35.0`（Windows 社区 wheel，`SystemPanic/vllm-windows`）等（见 `pyproject.toml`）。复刻命令与环境坑（Windows UTF-8、`VLLM_CUDART_SO_PATH`、8GB 显存 `--limit-mm-per-prompt`、`opencv-python-headless`/`fastapi` overrides 等）见 [安装指南](docs/installation.md#安装)，**复刻环境前必读**。
- 决议记录（2026-12-21，MOSS-Transcribe-Diarize 已接入）：任务级选项 `enhance`（预处理/降噪开关，可在上传页勾选）与 `asr_engine`（`funasr` VAD+ASR / `moss` MOSS-ASR 二选一）见 `06-moss-asr.md`；MOSS 方案 5 分钟分块 + 10s 重叠 + 跨块参考音频（每说话人一句 3s 间隔静音、5s 倍数凑整、短提示词）沿用 S01/S02 编号，且以 MOSS 切分为准（不套桥接/拆句/边界吸附）；vLLM 服务由后端按需拉起常驻、页面按钮/POST 停止、切回 FunASR 任务前自动停止。实测：降噪（FRCRN_SE_16K）对 MOSS 是拖累（用户决定勾选则照用）；10 分钟音频 MOSS 端到端通过、跨块说话人编号一致；5 分钟片段 vLLM ~8~10s vs Transformers ~62s。
  - 关键坑：MOSS 参考前缀块**只用默认转写提示词、不追加任何指令**（实测模型照常输出时间戳并把参考段按序标成 S01/S02，后处理按记录的 `ref_total_ms` 丢弃；长指令"沿用编号/不要转写/跳过"反而会丢时间戳格式 → diarized 解析 400）。
- 参考仓库代码：`参考仓库代码/ClearerVoice-Studio`、`参考仓库代码/FunASR`（本地克隆，已加入 `.gitignore`）。
- 模型缓存：`data/models/clearvoice/checkpoints/{FRCRN_SE_16K,MossFormer2_SR_48K}`、`data/models/modelscope/models/`（paraformer-zh/fsmn-vad/ct-punc/cam++）、`data/models/moss-transcribe-diarize/`（MOSS-Transcribe-Diarize 1.8GB，vLLM 用）；`huggingface.co` 直连不可达时用 `HF_ENDPOINT=https://hf-mirror.com`。
- 测试：`tests/` 共 70 项，假模型模式（`AIVLOG_FAKE_MODELS=1`）全部通过（含 `tests/test_moss.py`：任务选项、分块/参考音频/说话人映射、MOSS 假模型全流程与未识别片段补跑）。
- 真实模型端到端已实测：上传 → 预处理 → FRCRN_SE_16K 增强（16k）→ FunASR（paraformer-zh+fsmn-vad+ct-punc+cam++ 聚类，16k）→ 连续化/拆句/边界吸附 → 逐片段 MossFormer2_SR_48K 升采样（16k→48k）+ 响度归一 + MP3 编码分说话人目录 → `result.json`；片段重处理与导出 JSON 也已在 GPU 服务上跑通。
- 前端 `frontend/`（Vue 3 + Vite + TypeScript）已实现三条路由（上传/任务列表、工作区片段列表、片段编辑页），`npm run build` 通过并被 FastAPI 静态托管；已用浏览器实测上传、列表、播放、筛选、编辑保存、重处理、导出下载。
- 环境：Python 3.12.13、ffmpeg/ffprobe 8.1.1、Node v24.16、RTX 4060 Laptop 8GB（CUDA 可用）。

### 设计文档索引

| 文件 | 内容 |
|---|---|
| `docs/design/00-overview.md` | 目标与边界、需求→模块映射、总架构、模块清单、数据流、设计原则 |
| `docs/design/01-audio-pipeline.md` | 管线：预处理、分段偏移合并、增强、ASR 归一化、连续时间轴、输出阶段逐片段升采样(16k→48k)、响度归一、切分/MP3、片段重处理、资源预估 |
| `docs/design/02-backend-framework.md` | FastAPI 模块、`configs/default.yaml` 全量配置、工作区目录与原子写、任务队列状态机、进度、API 契约、编辑/重处理事务、安全校验、测试钩子 |
| `docs/design/03-frontend.md` | 三条路由、上传页、工作区纵向片段列表、说话人筛选、独立编辑页、组件清单、错误处理、需求逐条对照 |
| `docs/design/04-data-model-and-export.md` | 数据模型（Segment/Speaker/Result）、连续性不变量、`result.json`/`task.json`/`progress.json`/`operations`/`manifest`、导出 JSON 契约 |
| `docs/design/05-deployment-and-testing.md` | 环境依赖、演示安全、启动方式、单元测试矩阵、真实模型验证计划、验收对照表、风险缓解 |

### 实际目录结构

```
AIVlogVoice/
├── backend/
│   ├── main.py                  ← FastAPI 入口（启动 worker、注册路由、静态托管 SPA）
│   ├── config.py                ← YAML + 环境变量配置加载、模型缓存环境
│   ├── api/                     ← tasks.py / segments.py / operations.py / speakers.py / deps.py
│   ├── services/                ← workspace.py / task_queue.py / progress.py / export.py / cleanup.py
│   ├── pipeline/                ← preprocess.py / models.py / enhance.py / super_resolution.py / asr.py /
│   │                              contiguity.py / loudness.py / splitter.py / reprocess.py / offsets.py /
│   │                              main_runner.py / speaker_cluster.py / ffmpeg_utils.py / errors.py
│   ├── processor/worker.py      ← job 分发（MainJob / SegmentReprocessJob）
│   └── models/schemas.py        ← Pydantic 模型
├── frontend/                    ← Vue 3 + Vite + TypeScript SPA（dist/ 由 npm run build 生成）
├── configs/default.yaml         ← 默认配置（模型 profile、阈值、编码参数）
├── data/                        ← 运行期数据（workspaces/tmp/logs/models），不入库
├── tests/                       ← pytest 单元/接口测试（conftest 使用假模型）
├── 参考仓库代码/                 ← 参考仓库克隆（不入库）
├── docs/                        ← requirements/ design/ discussion/
├── ai_read_this.md
└── pyproject.toml
```

## 5. 关键设计约定（编码时不可违背）

1. **原始音频只读**：`original/` 永不覆盖，中间产物与片段都是派生文件。
2. **时间轴以原始音频毫秒为准**：所有分段推理偏移在合并时加回（统一走 `offsets.py`，禁止业务层手写加法）。
3. **`result.json` 为单一事实来源**：schema 版本化（当前 `schema_version: 1`）；全部写 JSON 走临时文件 + `os.replace` 原子写；编辑/重处理在工作区锁内串行。
4. **连续时间轴不变量**：`segments[i+1].start_ms == segments[i].end_ms`、首段 `start_ms == 0`、末段 `end_ms == audio_duration_ms`、`start < end`、按时间升序；间隙补 `non_speech`，低置信标 `low_confidence`。
5. **模型/参数全部配置化**：增强模型名、超分模型名/开关、ASR 组合、阈值、编码参数、块大小全部走配置，不硬编码（超分模型名以实际安装的 ClearerVoice 版本为准，配置化规避选型不确定）。
6. **工作区/路径安全**：`Workspace.resolve()` realpath 必须位于工作区根内；`task_id/segment_id/speaker_id/导出文件名` 走白名单正则；ffmpeg 用参数数组不用 shell。
7. **进度模型**：阶段 + 阶段内进度 → `overall_percent`；`progress.json` 节流写入（≤0.5s 一次），HTTP 优先读内存进度。
8. **片段重处理**：不跑说话人聚类；先写临时 mp3 再 `os.replace` 替换；失败保持原 segment 与旧 mp3 不变；边界可微调（外扩上限 `reprocess.max_expand_ms` 默认 5000ms）并做连续性修补，不变量校验失败整体回滚。
   **按说话人重新后处理**：按现有边界从原始录音生成所选说话人的 MP3，跳过 ASR 和聚类，批量提交音频和响度数据。
9. **音频片段目录**：`output/speakers/<speaker_id>/<segment_id>.mp3`；`speaker_id == null` 放 `output/non_speech/<segment_id>.mp3`。
10. **导出 JSON**：按时间顺序包含全部片段（含 `low_confidence`/`non_speech`），字段含 `speaker_id`、`text`、`audio_file`（basename）；只含元数据不打包音频；导出为当时 `result.json` 的快照。
11. **演示安全**：无登录；默认绑定 `127.0.0.1`；上传大小限制 `max_upload_mb`、磁盘阈值 `disk_min_free_gb`、文件名清洗。

## 6. 常用命令（实现后生效）

> 依赖用 `uv` 管理；**复刻/重建环境按 [安装指南](docs/installation.md#安装)的完整命令与[环境排障](docs/installation.md#环境排障)列表执行**（含 cu132 源、`constraints.txt`/`overrides.txt`、vLLM Windows wheel 与启动环境变量），不要只执行裸 `uv pip install -e .`。本机 `.venv` 已合并好，可直接 `.venv/Scripts/python`。运行后端前确保 ffmpeg 在 PATH。

```bash
# 安装依赖（.venv；完整命令见 docs/installation.md）
uv pip install -e .   # 已装好时无需重跑；重建环境用 docs/installation.md 的完整命令

# 后端开发
.venv/Scripts/python -m uvicorn backend.main:app --reload --port 28736
# 前端开发
cd frontend && npm run dev          # Vite 28738，proxy /api -> 127.0.0.1:28736
# 前端构建 + 单进程演示部署
cd frontend && npm run build
.venv/Scripts/python -m uvicorn backend.main:app --host 127.0.0.1 --port 28736
# 测试
.venv/Scripts/python -m pytest tests/ -v
# 无 GPU/模型联调
AIVLOG_FAKE_MODELS=1 .venv/Scripts/python -m uvicorn backend.main:app --port 28736
# 可选：vLLM 跑 MOSS-Transcribe-Diarize（启动命令见 docs/installation.md 的「手动启动 vLLM」）
```

- 配置文件只提供模板（如 `.env.example`），真实 `.env` 不入库、不读取；模型缓存路径等本机路径写入本地环境变量。
- 日志调试：支持 `AIVLOG_LOG_LEVEL=DEBUG` 输出分块/模型阶段细节，默认 INFO；worker 日志带 `task_id`/`op_id`、阶段名便于排查（见 `02-backend-framework.md` §9）。

环境变量：`AIVLOG_CONFIG`（配置文件路径，默认 `configs/default.yaml`）、`AIVLOG_DATA_DIR`（数据根目录）、`AIVLOG_FAKE_MODELS=1`（假模型，用于测试/联调）、`AIVLOG_LOG_LEVEL`；模型缓存由 `storage.model_cache_dir` 推导 `MODELSCOPE_CACHE` / `HF_HOME` / `HF_HUB_CACHE`（详见 `05-deployment-and-testing.md` §1.1）。

## 7. 编码注意事项

- **.env 安全**：`.env` 里可能有 API key / 凭证，禁止直接读取此文件，只读 `.env.example` 模板替代；密钥只走环境变量，不在代码中硬编码、不在日志/回复中回显。（本机已有 `.venv`，以 `pyproject.toml` + `uv` 管理依赖）
- 任何项目开始前必须向用户确认理解是否出现偏差；用户提需求后先复述、再阐述现状、最后说明理解与可能的困难。
- 当用户质疑功能、代码、BUG 时，可能是需求和用户理解不一致，因此和用户讨论时先抛出这个问题是在哪个需求下的。
- 文件命名**禁止**出现 `phaseX`（如 `phase2`、`phase_2`）等阶段性标识。文件名应反映功能含义，而非开发阶段。
- 任何代码修改前，先说明改哪里、怎么改、为什么，经人类同意后再动手；不要擅自修改未确认的方案。
- 在实施过程中如果遇到设计上没有提到的问题，需要立即停下来和人类商议，不要私自决定方案（尤其涉及目录组织、接口设计、技术选型、命名约定等结构性决策）。
- 在实施过程中，如果修改了设计，需要同步修改 `docs/design/` 下的文件，时刻保持代码和设计一致。改动设计后设计文档里不写「变更」「新增」这类历史措辞——交付物只有最终代码与最终设计。
- 当单元测试失败时，需要率先检查是不是功能代码的问题、需求理解是不是有偏差，而不是去改测试用例的代码。
- 代码改动超过 200 行时（提示词和文档改动不算代码）需要创建子任务做 code review；返回的 review 结果需确认是否真为 BUG，确认 BUG 时先看 `docs/` 设计是否有漏洞，有则向人类确认。
- 代码改动超过 300 行时，还需要额外创建子任务审核代码结构是否合理（功能模块划分是否重叠、有无死代码等代码结构问题）；子任务不依赖上下文。
- 派子智能体（Agent）审核/调研时若报 `503 No available channel for model ...`：是 `~/.claude/settings.json` 的 `CLAUDE_CODE_SUBAGENT_MODEL` 残留指向已删的模型通道，派 Agent 时显式传 `model: "fable"` 绕过。（其他可用模型：Opus -> deepseek-flash、Haiku -> glm-3.5-flash）
- 查 BUG 时考虑加日志让用户复现，而不是瞎猜代码漏洞。
- 实施过程中可以参考 `docs/discussion/` 下的讨论方案（如 `vlog_audio_processing_solution.md` 的技术选型、模型调用示例），但讨论方案是历史过程产物，与 `docs/requirements/原始需求.md` 或 `docs/design/` 有差异时以需求与 design 为准；遇到差异需与人类确认。
- `docs/design/` 是开发设计文档，但可能不够细、有遗漏，务必先读 `docs/requirements/原始需求.md` 与 `docs/design/00-overview.md`，并按其索引阅读相关主题文档；前端与后端对接以 `docs/design/02-backend-framework.md` §6（API 契约）和 `docs/design/04-data-model-and-export.md`（数据模型与导出 schema）为准，这两份比其它文档更具体，务必阅读。
- 代码编写过程中如果发现设计文档细节需要补充，反过来补充 `docs/design/` 对应文档；交付新功能后同步更新本文件（目录结构、进度、约定）。
- 修复代码的过程中，如果出现较大的设计变动或结构调整，可考虑直接重写文件。
- 代码中禁止使用无关紧要的 Unicode emoji characters。

## 8. 接入开发前要做的第一件事

1. 读本文件 → 读 `docs/requirements/原始需求.md` → 读 `docs/design/00-overview.md` 及相关主题文档
2. 补齐依赖（`pyproject.toml` 目前 `dependencies = []`），安装 ClearerVoice / FunASR / torch(CUDA) / fastapi 等
3. 按 `docs/design/00-overview.md` §5 模块清单与 `docs/design/05-deployment-and-testing.md` §4 测试计划实现；实现中若遇到设计未覆盖的问题，立即停下来与人类商议，不要自行决定
4. 修改设计时同步改 `docs/design/`；交付新功能后同步更新本文件（目录结构、进度、约定）
