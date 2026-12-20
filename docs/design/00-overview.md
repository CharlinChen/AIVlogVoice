# 00 总览与架构

> 上游：`docs/requirements/原始需求.md`（需求）、`docs/discussion/vlog_audio_processing_requirements_and_framework_design.md`（讨论稿）。
> 本文给出需求到模块的映射、系统总架构、数据流和文档索引。

## 1. 目标与边界

AIVlogVoice 是一个本地部署、单用户（无需登录）的 Vlog 音频处理 Web 工具：

- 上传一份音频（可达 2 小时以上），自动生成独立工作区
- 自动执行：预处理 → 降噪/人声增强 → 频谱超分 → ASR（含匿名说话人聚类与句子级时间轴）→ 时间轴连续化 → 片段切分/响度归一/MP3 编码
- 前端按时间顺序展示全部片段（含低置信与疑似无人声片段），支持按说话人筛选、行内播放、编辑文本/说话人、对单一原始片段重新降噪+ASR（独立页面）
- 全部检查完可导出 JSON（说话人 ID、ASR 文本、片段音频文件名）

不在范围内：用户登录/多租户、跨任务说话人身份关联、实时流式处理、逐字对齐、背景音乐分离默认步骤（参考方案 §2.2）。

## 2. 需求 → 模块映射

| 需求点 | 承载模块 | 设计文档 |
|---|---|---|
| F1/I6/I8 前端页面、纵向片段列表、筛选、编辑页 | `frontend/` | `03-frontend.md` |
| F2/I1 上传、工作区隔离、过程文件落盘 | `api/files.py`、`services/workspace.py` | `02-backend-framework.md` §3、§4 |
| F3 降噪、人声增强 | `pipeline/enhance.py`、`pipeline/models.py` | `01-audio-pipeline.md` §4 |
| I5 频谱超分 | `pipeline/super_resolution.py` | `01-audio-pipeline.md` §5 |
| F3/I3 ASR、时间轴、说话人 ID | `pipeline/asr.py` | `01-audio-pipeline.md` §7 |
| I7 低置信/无人声片段、连续时间轴 | `pipeline/contiguity.py` | `01-audio-pipeline.md` §8 |
| I4/I5 片段切分、响度归一、MP3 分说话人目录 | `pipeline/splitter.py`、`pipeline/loudness.py` | `01-audio-pipeline.md` §6、§9 |
| I2 后台处理、进度条 | `services/task_queue.py`、`services/progress.py`、`processor/worker.py` | `02-backend-framework.md` §4、§5 |
| I8 片段编辑、原始片段重处理 | `api/segments.py`、`pipeline/reprocess.py` | `01-audio-pipeline.md` §10、`02-backend-framework.md` §4.8 |
| I9 导出 JSON | `services/export.py` | `04-data-model-and-export.md` §4 |
| F4 演示安全 | `config.py`、`api` 中间件 | `05-deployment-and-testing.md` §2 |
| 可配置模型 | `config.py`、`configs/*.yaml` | `02-backend-framework.md` §6 |

## 3. 系统架构

```text
┌─────────────────────────────────────────────────────────────┐
│ 前端 SPA（Vue 3 + Vite）                                      │
│  上传页 / 工作区片段页 / 片段编辑页（独立路由）                 │
└───────────────┬─────────────────────────────────────────────┘
                │ HTTP/JSON REST + 音频文件（支持 Range）
┌───────────────▼─────────────────────────────────────────────┐
│ 后端进程（Python 3.12, FastAPI + uvicorn）                    │
│  api/  ── 路由、参数校验、静态音频服务、导出                    │
│  services/ ── 工作区存储、任务队列、进度、导出                  │
│  worker 线程 ── 优先级串行队列（主处理任务 / 片段重处理任务）     │
│  pipeline/ ── 各阶段处理器 + ClearerVoice/FunASR 适配层       │
└───────────────┬─────────────────────────────────────────────┘
                │ 文件读写（原子写）
┌───────────────▼─────────────────────────────────────────────┐
│ 工作区目录 data/workspaces/<task_id>/                         │
│  original/  work/  output/speakers/<speaker_id>/              │
│  output/non_speech/  result.json  progress.json  exports/     │
└─────────────────────────────────────────────────────────────┘
  外部依赖：ffmpeg/ffprobe（子进程）、ClearerVoice（GPU）、FunASR（GPU）
```

### 3.1 进程与部署形态

- 单后端进程：FastAPI 提供 HTTP API；进程内一个后台 worker 线程按优先级串行消费任务（同一时刻只有一个 GPU 推理任务）。演示场景下可接受内存队列；重启后未完成任务标 `interrupted`，可手动重试。
- 模型在 worker 中按需懒加载并在进程内缓存；一次只加载当前阶段需要的模型，阶段结束不释放、进程退出释放（显存按需上限见 `01` §11）。
- ffmpeg/ffprobe 通过子进程调用。

### 3.2 模块清单

```text
backend/
  main.py                 应用入口（创建 FastAPI、启动 worker、注册路由）
  config.py               配置加载（YAML + 环境变量），模型 profile
  api/
    tasks.py              上传/列表/详情/删除/结果/导出
    segments.py           片段 PATCH、重处理、音频播放
    operations.py         重处理操作状态查询
  services/
    workspace.py          工作区路径、result/progress 原子读写、工作区锁
    task_queue.py         优先级队列、任务状态机、worker 循环
    progress.py           阶段进度计算与落盘
    export.py             导出 JSON 生成
    cleanup.py            工作区删除与过期清理
  pipeline/
    preprocess.py         ffprobe 读取、格式归一、16k/48k WAV 生成
    models.py             ClearerVoice/FunASR 模型加载与缓存
    enhance.py            降噪/人声增强
    super_resolution.py   频谱超分
    asr.py                FunASR 调用与结果归一化
    contiguity.py         间隙补全、低置信/无语音标注、时间轴连续化
    loudness.py           响度测量、增益计算、限幅
    splitter.py           片段切分、超分、响度、MP3 编码、目录落地
    reprocess.py          片段级重处理（切片→增强→超分→ASR→重编码）
    offsets.py            分段推理偏移合并工具
  processor/
    worker.py             job 分发（MainJob / SegmentReprocessJob）
  models/
    schemas.py            Pydantic 请求/响应、内部数据模型
frontend/                 Vue 3 + Vite SPA（见 03）
configs/
  default.yaml            默认配置（模型 profile、阈值、编码参数）
data/                     运行期数据（工作区、上传临时目录），不入库
```

## 4. 主流程数据流

```text
上传音频
  │ POST /api/tasks（流式落盘 original/<清洗文件名>）
  ▼
[queued] ──worker──▶ preprocess ─▶ enhance ─▶ super_resolution ─▶ asr
                                                                 │
  normalize（归一化 + 偏移回到原时间轴） ◀──────────────────────────┘
  contiguity（补空 + 低置信/无语音标注，时间轴连续）
  split（切分 → 每段响度归一 + 超分 + MP3 编码 → 分说话人目录）
  finalize（result.json 原子写、status=done）
  │
  ▼
前端轮询 GET /api/tasks/{id} 获取状态与进度
前端加载 GET /api/tasks/{id}/result 渲染纵向片段列表
  │
  ├─ 播放：GET /api/tasks/{id}/segments/{seg_id}/audio
  ├─ 筛选：前端按 speaker_id 过滤
  ├─ 编辑：PATCH /api/tasks/{id}/segments/{seg_id}
  └─ 重处理：POST /api/tasks/{id}/segments/{seg_id}/reprocess
        → 队列（高优先级）→ 切原始片段 → enhance → (super_resolution) → asr
        → 更新片段并重编码 mp3 → 回写 result.json
  │
  ▼
导出：POST /api/tasks/{id}/export → exports/export_<ts>.json → 下载
```

## 5. 核心设计原则

1. **原始音频只读**：`original/` 永远不覆盖；中间产物与片段都是派生文件。
2. **时间轴以原始音频毫秒为准**：所有分段推理的偏移在合并时加回。
3. **`result.json` 为单一事实来源**：schema 版本化；原子写；编辑/重处理串行持工作区锁。
4. **连续时间轴**：Segment 列表严格覆盖 `[0, audio_duration_ms]`、无重叠、无空洞、按开始时间升序。
5. **模型/参数全部配置化**：增强模型、超分开关与模型、ASR 组合、阈值、编码参数均走配置，不硬编码。
6. **演示级安全**：路径限制在工作区内，上传校验大小与类型。

## 6. 文档索引

| 文档 | 内容 |
|---|---|
| `00-overview.md` | 本文：需求映射、总架构、数据流 |
| `01-audio-pipeline.md` | 音频处理管线与算法细节（含片段重处理） |
| `02-backend-framework.md` | 后端模块、任务队列、存储、API 契约、配置 |
| `03-frontend.md` | 前端页面、组件、交互、API 对接 |
| `04-data-model-and-export.md` | 内部数据模型、`result.json`、导出 JSON schema |
| `05-deployment-and-testing.md` | 环境依赖、部署、演示安全、测试与验证计划 |
