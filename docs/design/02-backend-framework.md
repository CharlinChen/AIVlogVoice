# 02 后端框架设计

技术栈：Python 3.12、FastAPI、uvicorn、Pydantic v2、PyYAML、ffmpeg/ffprobe 子进程、ClearerVoice、FunASR。
无数据库；文件系统（每任务工作区目录）为持久化存储。

## 1. 进程模型

- **单进程**：`uvicorn backend.main:app`。启动时创建 `TaskQueue` 与后台 worker 线程。
- **GPU 串行**：worker 线程同一时刻只执行一个 job；GPU 只被该线程使用。MOSS-ASR 方案的 vLLM 服务是进程内管理的常驻子进程（`services/vllm_server.py`，见 06 §3）：MOSS 任务开始时拉起、处理完保留；页面按钮手动销毁；开始执行 FunASR 任务时若其在运行先销毁。
- **HTTP 线程**：只处理请求、读写 JSON（小文件）、响应音频（大文件用 `FileResponse`/流式，支持 Range）。
- 工作区锁：每个 task 一个 `threading.RLock`（进程内），保护「编辑/重处理 vs HTTP 请求读写」的并发。

## 2. 配置（configs/default.yaml）

```yaml
server:
  host: 127.0.0.1
  port: 28736
  max_upload_mb: 8192          # 单文件上传上限
  disk_min_free_gb: 20         # 上传前磁盘剩余阈值

storage:
  data_dir: ./data
  workspaces_dir: ./data/workspaces
  upload_tmp_dir: ./data/tmp
  logs_dir: ./data/logs
  model_cache_dir: ./data/models   # ClearerVoice / ModelScope / HuggingFace 模型缓存根目录

ffmpeg:
  bin: ffmpeg                     # 可配置为绝对路径
  ffprobe_bin: ffprobe

model_profile: default         # 可引用 profiles 段中的一份配置

profiles:
  default:
    enhance:
      enabled: true
      model: FRCRN_SE_16K        # ClearerVoice 模型名
    sr:
      enabled: true
      model: MossFormer2_SR_48K  # ClearerVoice 超分模型名（以实际版本为准，可配置）
      input_sr: 16000
      output_sr: 48000
    asr:
      device: cuda:0
      model: paraformer-zh
      vad_model: fsmn-vad
      punc_model: ct-punc
      spk_model: cam++
      spk_mode: punc_segment
      max_num_spks: 8
      preset_spk_num: null
      spk_chunk_size: 2048      # 长音频说话人聚类分段大小（见 01 §7.1）
      spk_cluster_samples: 10   # 每段每说话人抽样数（二次聚类建立对应关系）
      batch_size_s: 300
      input_source: enhanced     # enhanced | original
      low_confidence_threshold: 0.5
  lightweight:                   # 示例 profile：无 GPU 时用
    enhance: {enabled: false, model: FRCRN_SE_16K}
    sr: {enabled: false, model: MossFormer2_SR_48K, input_sr: 16000, output_sr: 48000}
    asr: {device: cpu, model: paraformer-zh, vad_model: fsmn-vad, punc_model: ct-punc, spk_model: cam++, spk_mode: punc_segment, max_num_spks: 8, spk_chunk_size: 2048, spk_cluster_samples: 10, batch_size_s: 120, input_source: original, low_confidence_threshold: 0.5}

pipeline:
  chunk_ms: 30000
  overlap_ms: 1000
  dedupe_window_ms: 500
  bridge_gap_ms: 800
  min_non_speech_ms: 100
  max_segments: 5000

loudness:
  enabled: true
  target_lufs: -16
  min_gain_db: -12
  max_gain_db: 18
  peak_limit_db: -1.0
  silence_lufs: -60
  apply_to_non_speech: false

encode:
  format: mp3
  codec: libmp3lame
  lame_q: 4
  sample_rate: 48000

split:
  speaker_gain:
    max_gain_db: 24
    peak_dbfs: -1
  source: enhanced                # 无说话人片段音源，enhanced 或 original
  concurrency: 4                  # 全程无说话人时的 ffmpeg 并发进程数

reprocess:
  max_segment_ms: 60000
  max_expand_ms: 5000
  context_pad_ms: 0

moss:                          # ASR 方案二选一中的 MOSS-ASR（06 文档）；asr_engine=moss 时生效
  recovery:
    min_ms: 500
  chunk_ms: 300000             # 5 分钟分块
  overlap_ms: 10000            # 相邻块重叠 10 s
  reference:
    max_sentence_ms: 10000     # 每说话人参考音频取一句完整句子（不超此长度）
    edge_pad_ms: 100           # 参考句前后上下文余量
    gap_ms: 3000               # 说话人之间静音间隔
    pad_multiple_ms: 5000      # 参考前缀总长按 5 s 倍数向上取整
    prompt_suffix: ""          # 参考前缀块只用默认转写提示词；不追加指令（实测模型照常输出时间戳并给参考段标 S01/S02，后处理按 ref_total_ms 丢弃；长指令会丢时间戳格式）
  vllm:
    base_url: http://127.0.0.1:8898
    served_model_name: moss-transcribe-diarize
    model_dir: ./data/models/moss-transcribe-diarize
    max_model_len: 16384
    gpu_memory_utilization: 0.55
    max_num_seqs: 1
    audio_limit_samples: 160000
    max_completion_tokens: 8192
    request_timeout_s: 600
    startup_timeout_s: 300
    bin: null                  # vllm 可执行文件；null 时用 <venv>/Scripts/vllm.exe
    cudart_path: null          # Windows VLLM_CUDART_SO_PATH；null 时自动查找 site-packages 下的 cudart64_13.dll

queue:
  max_pending_jobs: 64
```

### 2.1 模型缓存与镜像环境

`config.py` 的 `setup_model_env(cfg)` 在模型加载前把缓存环境变量指向 `storage.model_cache_dir` 下的子目录：`MODELSCOPE_CACHE`（FunASR 模型，默认 `<model_cache_dir>/modelscope`）与 `HF_HOME` / `HF_HUB_CACHE`（ClearerVoice checkpoint，默认 `<model_cache_dir>/huggingface`），已存在的外部环境变量优先。ClearerVoice 的 `checkpoint_dir` 解析规则为工作目录 `checkpoints/<model_name>`，加载模型时代码在 `model_cache_dir/clearvoice` 下工作并将 `clearvoice/checkpoints/<model_name>` 作为目标目录；HuggingFace 不可直连时由 `HF_ENDPOINT`（如 `https://hf-mirror.com`）指向镜像。

配置加载：`config.py` 读取 YAML，支持环境变量覆盖（`AIVLOG_<SECTION>__<KEY>`），启动时校验必需字段；`GET /api/config` 可暴露非敏感视图给前端（模型 profile、阈值等）。

## 3. 工作区与存储（services/workspace.py）

### 3.1 目录布局

```text
data/workspaces/<task_id>/
  task.json                 # 任务元信息：文件名、原始路径、时长、状态、创建/更新时间
  original/<source_name>    # 原始上传文件（只读）
  work/
    audio_original_16k.wav
    audio_original_48k.wav        # 可选（增强模型为 48K 型号时）
    audio_enhanced.wav            # 整轨增强
    audio_superres_48k.wav        # 整轨超分
    audio_normalized.wav          # 整轨响度归一
    raw_segments/<seg>_orig.wav   # 重处理切出的原始片段
    manifest.json                 # 各阶段产物状态 + 参数指纹
  output/
    speakers/<speaker_id>/<segment_id>.mp3
    non_speech/<segment_id>.mp3
  result.json               # 归一化结果（单一事实来源，见 04）
  progress.json             # 当前进度与最近错误
  operations/<op_id>.json   # 片段重处理操作记录
  exports/export_<ts>.json
```

`task_id` 生成：`YYYYMMDD_HHMMSS_<6位随机>`（碰撞则重生成），同时保证文件系统安全。

### 3.2 上传处理

- `GET /api/config` 返回 `processing_options=true`，用于区分支持六项处理选项的后端。
- `POST /api/tasks`（multipart，字段 `file`；可选字段见 06 §1 的六个布尔开关、兼容字段 `enhance` = `true|false`、`asr_engine` = `funasr|moss`，缺省 `enhance` 跟随 profile、`asr_engine=funasr`，非法值 400 `invalid_option`）：流式读取（`UploadFile.file` 分块 1MB）写入 `upload_tmp/<uuid>`，同时累计字节数；超 `max_upload_mb` 返回 413。选项写入 `task.json.options`；对 `asr_engine=moss` 的任务基础设施校验（vLLM 二进制/模型目录存在，缺失 400 `moss_unavailable`）。
- 文件名清洗：取 basename，去除路径分隔符与控制字符，保留扩展名；空名用 `audio.<ext>`；同名不覆盖（task_id 隔离）。
- 检查磁盘剩余 `disk_min_free_gb`，不足返回 507。
- 创建 task_id 与工作区、移动 tmp 文件到 `original/`，写 `task.json`（status `queued`），入队 MainJob，返回 `201 {task_id, status}`。
- ffprobe 校验（时长、音轨）在 preprocess 阶段做；若校验失败则任务 failed（避免上传请求阻塞）。

### 3.3 原子读写

- `write_json_atomic(path, obj)`：写 `path.tmp` → `flush + fsync` → `os.replace`。
- `read_json(path, default=None)`。
- 所有 `result.json` / `progress.json` / `task.json` 更新都走原子写；工作区内相对路径统一用 POSIX 风格存入 JSON。

### 3.4 路径安全

`Workspace.resolve(rel_path)`：`os.path.realpath` 后必须位于 `os.path.realpath(workspace_root)` 之内，否则 400。所有来自请求的路径/ID 参数先做格式校验：`task_id ∈ [0-9A-Za-z_\-]+`，`segment_id ∈ [0-9A-Za-z_\-]+`，`speaker_id ∈ [0-9A-Za-z_\-]+`。

## 4. 任务队列（services/task_queue.py、processor/worker.py）

### 4.1 数据模型

```python
class JobKind(str, Enum):
    MAIN = "main"              # 整条音频主处理
    SEGMENT_REPROCESS = "segment_reprocess"

@dataclass
class Job:
    kind: JobKind
    task_id: str
    payload: dict              # MAIN: {}; REPROCESS: {segment_id, op_id, start_ms?, end_ms?, speaker_id?}
    enqueued_at: float
    priority: int              # 越小越先：REPROCESS=0, MAIN=1
```

队列：`queue.PriorityQueue`，key = `(priority, seq)`。worker 线程循环 `get()` 执行，捕获异常。

### 4.2 任务状态机（task.status）

```text
queued ──▶ running ──▶ done
                  └──▶ failed ──(retry)──▶ queued
(服务重启) queued/running ──▶ interrupted ──(retry)──▶ queued
```

- 启动时扫描所有工作区 `task.json`：status ∈ {queued, running} → `interrupted`，`progress.json` 记原因 `server_restart`。
- `POST /api/tasks/{id}/retry` 仅允许 failed / interrupted。

### 4.3 进度（services/progress.py）

`progress.json`:

```json
{
  "status": "running",
  "stage": "asr",
  "stage_index": 4,
  "stage_count": 8,
  "stage_progress": 0.42,
  "overall_percent": 58.3,
  "message": "FunASR 识别中 (42%)",
  "updated_at": 1766200000.0,
  "error": null
}
```

阶段权重（和 100）：

| stage | 权重 |
|---|---|
| preprocess | 5 |
| enhance | 30 |
| super_resolution | 30 |
| pre_loudness | 4 |
| asr | 38 |
| normalize+contiguity | 2 |
| split | 22 |
| finalize | 3 |

图例：`super_resolution` 已不是主流程阶段（升采样在 `split` 阶段逐片段执行，进度包含在 split 的 22 里）。`split` 的进度按已完成片段数/总片段数推进（每片段含升采样 + 响度归一 + MP3 编码）。

- 阶段内进度：长阶段按分块已处理时长/总时长（enhance）或 FunASR 回调/分块（asr）或已完成片段数/总片段数（split）估算；没有细粒度进度时用阶段开始即 0.1、结束 1.0，或按块粒度推进。
- 写入节流：内存计算，最多每 0.5s 落盘一次 `progress.json`；HTTP `GET /api/tasks/{id}` 优先读内存 progress（worker 更新共享 dict）避免频繁读盘。
- 前端展示为进度条 `overall_percent` + 阶段文字。

### 4.4 任务间隔离与恢复

- MainJob 失败不影响其他工作区；单任务文件独立。
- `operations/<op_id>.json` 记录重处理操作状态（queued/running/done/failed + stage + error），供编辑页轮询。

## 5. 主处理 Pipeline 编排（pipeline/main_runner.py）

```python
def run_main(job, ctx):
    ws = ctx.workspace(job.task_id)
    with ws.lock():
        task = ws.task()
        task.status = "running"; ws.save_task(task)
        try:
            stages = build_stages(cfg, manifest_skip=True)
            duration_ms = None
            for i, (name, weight, fn) in enumerate(stages):
                ctx.progress.start_stage(name, i, total=len(stages))
                out = fn(ws, ctx.progress, cfg, state)   # state 携带 duration_ms 等
                manifest.mark(name, inputs_fingerprint, outputs)
            ws.save_result(state["result"])
            task.status = "done"
        except PipelineError as e:
            task.status = "failed"; ctx.progress.fail(e.stage, str(e))
        finally:
            ws.save_task(task)
```

- 各 stage 函数签名 `fn(ws: Workspace, progress: ProgressReporter, cfg: Config, state: dict) -> None`，只从工作区读写文件，结果汇总到 `state`，由 finalize 构造 `result.json`（见 04）。
- `build_stages` 根据配置跳过被禁用阶段（如 `enhance.enabled=false`）；`result.json` 中记录 `pipeline_config` 快照。

## 6. API 契约

统一前缀 `/api`；JSON 请求/响应；错误格式：

```json
{ "error": { "code": "not_found", "message": "...", "detail": null } }
```

| 方法 | 路径 | 请求 | 响应 | 说明 |
|---|---|---|---|---|
| POST | `/api/tasks` | multipart `file`（+ 06 §1 处理选项与 `asr_engine`） | 201 `{task_id, status:"queued", filename}` | 上传并创建任务（选项见 06 §1） |
| GET | `/api/tasks` | – | `[{task_id, filename, duration_ms, status, overall_percent, stage, created_at, updated_at}]` | 按创建时间倒序 |
| GET | `/api/tasks/{task_id}` | – | TaskDetail（下表） | 轮询用 |
| DELETE | `/api/tasks/{task_id}` | – | 204 | 删除工作区；queued/running 不允许（409） |
| POST | `/api/tasks/{task_id}/retry` | – | 202 `{status:"queued"}` | failed/interrupted 可重试 |
| GET | `/api/tasks/{task_id}/result` | `?include_audio_urls=true` | Result（见 04 §3） | 前端加载片段列表 |
| GET | `/api/tasks/{task_id}/segments/{segment_id}/audio` | Range 可选 | `audio/mpeg` 流 | 播放片段 |
| PATCH | `/api/tasks/{task_id}/segments/{segment_id}` | `{text?, speaker_id?}` | 更新后的 Segment（含 `speakers`、`audio_url`） | 编辑保存 |
| GET | `/api/tasks/{task_id}/segments/{segment_id}` | – | 单个 Segment（含 `speakers`、`audio_url`） | 编辑页回填/刷新 |
| POST | `/api/tasks/{task_id}/segments/{segment_id}/reprocess` | `{start_ms?, end_ms?, options?, tail_extension_ms?}` | 202 `{op_id}` | 片段重处理（高优先级入队） |
| POST | `/api/tasks/{task_id}/timeline/speaker_postprocess` | `{speaker_id?, options?: {post_enhance?, post_sr?, post_loudness?, enhancement?}}` | 202 `{op_id, status}` | 从原始录音重做音频后处理，`speaker_id` 省略或为 `null` 时处理全部已分配的片段，操作结果返回 `processed_segments` |
| GET | `/api/operations/{op_id}` | – | `{op_id, task_id, segment_id, status, stage, progress, error}` | 编辑页轮询 |
| GET | `/api/tasks/{task_id}/speakers` | – | `[{speaker_id, display_name, count}]` | 说话人筛选/编辑下拉 |
| POST | `/api/tasks/{task_id}/speakers` | `{speaker_id, display_name?}` | 201 | 新建说话人（可选） |
| PATCH | `/api/tasks/{task_id}/speakers/{speaker_id}` | `{display_name?}` | 200 | 重命名显示名（可选） |
| POST | `/api/tasks/{task_id}/export` | – | 201 `{filename, download_url}` | 生成导出 JSON |
| GET | `/api/tasks/{task_id}/exports/{filename}` | – | `application/json` 下载 | 导出下载 |
| GET | `/api/config` | – | 前端可用的配置子集（profile 名、阈值等） | – |
| GET | `/api/moss/status` | – | `{state, base_url, pid, model, error}` | vLLM 服务状态（`stopped|starting|running|stopping`，见 06 §3） |
| POST | `/api/moss/stop` | – | 202 `{state:"stopping"}` | 手动销毁 vLLM 服务；有 MOSS 任务/重处理运行中时 409 `moss_busy` |

TaskDetail:

```json
{
  "task_id": "20261220_101500_ab12cd",
  "filename": "vlog_001.wav",
  "duration_ms": 7300000,
  "status": "running",
  "stage": "asr",
  "overall_percent": 58.3,
  "message": "FunASR 识别中 (42%)",
  "error": null,
  "created_at": 1766200000.0,
  "updated_at": 1766200100.0,
  "operations": [
    {"op_id": "...", "segment_id": "seg_0003", "status": "running", "stage": "enhance"}
  ]
}
```

### 6.1 语义细节

- `POST /api/tasks` 上传成功返回 `201 {task_id, status:"queued", filename}`；上传大小超限返回 413，磁盘空间不足返回 507，队列满返回 503，空文件返回 400；可选表单字段 `enhance`/`asr_engine` 非法返回 400 `invalid_option`；选项与取值规则见 06 §1。
- `DELETE /api/tasks/{task_id}` 仅允许非 queued/running 且无运行中 operation 的任务，否则 409。
- `GET /api/operations/{op_id}` 返回 `{op_id, task_id, segment_id, status, stage, progress, start_ms, end_ms, error, result, created_at, updated_at}`；`result` 含重处理后的 `text/kind/confidence/gain_db/start_ms/end_ms`。
- `PATCH` 请求字段可选；`speaker_id` 允许 `null` 或字符串；若传入不存在的 speaker，服务端自动创建到 `speakers` 列表（`speaker_N` 编号或用户自定义名）。改动文本/说话人不会改变 `start_ms/end_ms`。
- `POST reprocess`：`start_ms/end_ms` 省略时取片段当前值；若存在同片段运行中的操作返回 409；服务端入队后立即返回 `op_id`。
- `options` 使用与上传同名的预处理、后处理和 ASR 字段，保存在操作记录中。提供此字段时从原始录音切片，按本次选项处理。省略时沿用任务处理链。
- `tail_extension_ms` 以 100 ms 为单位，用于校验扩展只占用紧邻的无语音范围。校验在入队、执行和提交时进行，范围不足或已变化则拒绝提交。
- `GET result` 返回时为每段附加 `audio_url`（`/api/tasks/{id}/segments/{seg}/audio?v=<file_rev>`）避免浏览器缓存旧 mp3；播放通过该 URL。`include_audio_urls=false` 时不附加。
- 导出为同步操作（数据已齐），写入 `exports/` 后返回下载地址；同名文件覆盖（文件名带分钟级时间戳）。

## 7. 片段编辑/重处理的服务端事务

- 所有写 `result.json` 的路径（PATCH、重处理回写、边界修补）在 `workspace.lock()` 内完成：读最新 → 修改 → `write_json_atomic`。
- 重处理运行期间：segment 锁定集合 `locked_segments`（内存 + operation 文件），PATCH 该段返回 409，其他段可编辑。
- 重处理覆盖 mp3：先写 `output/.../<seg>.tmp.mp3` 再 `os.replace`；若说话人目录变化旧文件删除。`result.json` 中 `file_rev`（毫秒时间戳）随文件更新，用于 `audio_url` 版本参数。
- 重处理成功后若 `segment_id` 的目录发生变化（用户修改了 speaker），移动文件并更新 `audio_file`。

## 8. 目录与文件命名约定

- `segment_id`：`seg_0001` 起，按时间顺序；重处理后保持 `segment_id` 不变（前端定位稳定）。
- `op_id`：`op_` + 时间戳 + 随机 6 位。
- 导出：`export_YYYYMMDD_HHMMSS.json`。
- 所有 JSON 字段命名 `snake_case`。

## 9. 日志与诊断

- 使用标准 `logging`：控制台 + `data/logs/app.log`（滚动 10MB×5）；每条 worker 日志带 `task_id`/`op_id`/阶段。
- 任务诊断信息集中在 `task.json` 的 `events`（最近 100 条：时间、阶段、事件、详情），便于演示时排查。

## 10. 测试钩子

- `AIVLOG_FAKE_MODELS=1` 时 pipeline 阶段可替换为 `tests/fakes.py` 中的假实现（生成正弦/复制原音频、固定 sentence_info），用于前后端联调与自动化测试，不依赖 GPU/模型下载。
