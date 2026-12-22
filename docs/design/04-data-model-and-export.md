# 04 数据模型与导出

## 1. 内部数据模型（Pydantic / TS 对应）

```ts
type SegmentKind = "speech" | "low_confidence" | "non_speech";

interface Segment {
  segment_id: string;          // "seg_0001"，时间顺序，稳定不变
  start_ms: number;            // 原始音频时间轴
  end_ms: number;
  speaker_id: string | null;   // "speaker_0" | 自定义 | null
  text: string;                // ASR 文本（含标点）；non_speech 为空
  kind: SegmentKind;
  confidence: number | null;   // 0~1 或 null（模型不提供）
  gain_db: number;             // 响度归一所加增益（non_speech 默认 0）
  measured_lufs: number | null;
  audio_file: string;          // 相对工作区路径，如 output/speakers/speaker_0/seg_0001.mp3
  audio_url?: string;          // 仅 API 响应附带（含版本参数）
  file_rev: number;            // 音频文件版本（毫秒时间戳），编辑/重处理后变化
  edited: boolean;             // 文本或说话人被人工修改过
  reprocessed: boolean;        // 经过原始片段重处理
  updated_at: number;          // Unix 秒
}

interface Speaker {
  speaker_id: string;          // 内部 ID（目录名）
  display_name: string;        // 默认 "Speaker 1" 等，可改
  folder: string;              // 相对工作区目录，如 "output/speakers/speaker_0"
  segment_count: number;
}

interface Result {
  schema_version: 1;
  task_id: string;
  source_file: string;         // original/ 下相对路径
  audio_duration_ms: number;
  source_sample_rate: number | null;
  source_channels: number | null;
  pipeline_config: {           // 处理时的关键配置快照
    enhance: {enabled: boolean; model: string | null}; // 识别预处理
    processing?: Record<string, boolean>; // 06 §1 的六个布尔选项
    speaker_output?: {enabled: boolean; model: string | null}; // 说话人输出增强，旧任务可缺省
    sr: {enabled: boolean; model: string | null; output_sr: number | null};
    asr: {model: string; device: string; input_source: string; spk_mode: string};
    loudness: {enabled: boolean; target_lufs: number; max_gain_db: number; peak_limit_db: number};
    encode: {codec: string; lame_q: number; sample_rate: number};
  };
  speakers: Speaker[];
  segments: Segment[];
  timeline_notes: string[];    // 修补间隙/边界调整记录
  generated_at: number;
  updated_at: number;
}
```

### 1.1 字段规则

- `speaker_id`：FunASR 聚类编号 `spk` 映射为 `speaker_<spk>`（`speaker_0` 起）；`null` 表示无语音/未判定。自定义说话人 ID 必须匹配 `^[A-Za-z0-9_\-]{1,32}$`。
- `display_name` 默认：`speaker_0` → `Speaker 1`；`display_name` 独立于 `speaker_id`，改显示名不影响目录。
- `kind`：`speech`（有文本，置信度正常）、`low_confidence`（置信度低于阈值 或 检测到语音却无文本）、`non_speech`（间隙/静音/纯噪声，无文本无说话人）。
- 连续性不变量（由 pipeline 保证，前端/测试可校验）：
  1. `segments[i+1].start_ms == segments[i].end_ms`
  2. `segments[0].start_ms == 0`，`segments[-1].end_ms == audio_duration_ms`
  3. `start_ms < end_ms`
- `audio_file` 命名：`output/speakers/<speaker_id>/<segment_id>.mp3`；`speaker_id == null` 时 `output/non_speech/<segment_id>.mp3`。
- `speakers` 列表包含所有出现过的 `speaker_id`；无语音片段不产生 speaker 条目。删除最后一段后保留 speaker（`segment_count=0` 可显示）。

### 1.2 任务元信息 `task.json`

```json
{
  "task_id": "20261220_101500_ab12cd",
  "filename": "vlog_001.wav",
  "source_path": "original/vlog_001.wav",
  "status": "running",
  "duration_ms": 7300000,
  "options": {
    "enhance": true,
    "pre_enhance": true, "pre_sr": false, "pre_loudness": false,
    "post_enhance": true, "post_sr": true, "post_loudness": true,
    "asr_engine": "funasr"
  },
  "created_at": 1766200000.0,
  "updated_at": 1766200100.0,
  "events": []
}
```

- `options`：任务级选项（上传时写入，创建后不可修改）。六个处理选项及继承关系见 06 §1，`enhance` 兼容预处理降噪开关，`asr_engine` 为 `"funasr"` 或 `"moss"`（ASR 方案二选一，见 `06-moss-asr.md` §1）。缺省值：`enhance` 跟随 profile 的 `enhance.enabled`，`asr_engine="funasr"`。旧任务无 `options` 字段时按缺省值处理。

状态枚举：`queued` / `running` / `done` / `failed` / `interrupted`。

### 1.3 进度 `progress.json`

```json
{
  "status": "running",
  "stage": "asr",
  "stage_index": 4,
  "stage_count": 8,
  "stage_progress": 0.42,
  "overall_percent": 58.3,
  "message": "FunASR 识别中 (42%)",
  "error": null,
  "updated_at": 1766200100.0
}
```

### 1.4 操作记录 `operations/<op_id>.json`

```json
{
  "op_id": "op_1766200200_x1y2z3",
  "task_id": "20261220_101500_ab12cd",
  "segment_id": "seg_0003",
  "kind": "segment_reprocess",
  "status": "done",
  "stage": "finalize",
  "progress": 100.0,
  "start_ms": 4100,
  "end_ms": 6800,
  "error": null,
  "result": {"text": "看起来效果不错。", "kind": "speech", "confidence": 0.94, "gain_db": 3.2},
  "created_at": 1766200200.0,
  "updated_at": 1766200260.0
}
```

### 1.5 阶段产物清单 `work/manifest.json`

```json
{
  "stages": {
    "preprocess": {"done": true, "fingerprint": "sha256:...", "outputs": ["work/audio_original_16k.wav"]},
    "enhance": {"done": true, "fingerprint": "sha256:...", "outputs": ["work/audio_enhanced.wav"]},
    "asr": {"done": true, "fingerprint": "sha256:...", "outputs": ["work/asr_raw.json"]},
    "split": {"done": true, "fingerprint": "sha256:...", "outputs": ["output/speakers/speaker_0/seg_0001.mp3"]}
  }
}
```

`asr_raw.json` 保存归一化后、连续化之前的 ASR 原始句子（调试与重试复用）。

## 2. API 响应中的 Result

`GET /api/tasks/{task_id}/result` 返回上文 `Result`，并为每个 segment 增加 `audio_url`：

```json
"audio_url": "/api/tasks/20261220_101500_ab12cd/segments/seg_0003/audio?v=1766200300000"
```

`v` 取 `file_rev`（或 `updated_at` 毫秒），文件变更后 URL 变化，规避浏览器缓存。

## 3. 导出 JSON（需求 I9）

### 3.1 契约

文件路径：`exports/export_<YYYYMMDD_HHMMSS>.json`；UTF-8、`ensure_ascii=false`、2 空格缩进。

```json
{
  "schema_version": 1,
  "task_id": "20261220_101500_ab12cd",
  "source_file": "vlog_001.wav",
  "audio_duration_ms": 7300000,
  "exported_at": "2026-12-20T11:20:00+08:00",
  "speakers": [
    {"speaker_id": "speaker_0", "display_name": "Speaker 1"},
    {"speaker_id": "speaker_1", "display_name": "Speaker 2"}
  ],
  "segments": [
    {
      "segment_id": "seg_0001",
      "start_ms": 1200,
      "end_ms": 3500,
      "speaker_id": "speaker_0",
      "speaker_display_name": "Speaker 1",
      "text": "今天我们来测试这款设备。",
      "kind": "speech",
      "audio_file": "seg_0001.mp3"
    },
    {
      "segment_id": "seg_0002",
      "start_ms": 3500,
      "end_ms": 4100,
      "speaker_id": null,
      "speaker_display_name": null,
      "text": "",
      "kind": "non_speech",
      "audio_file": "seg_0002.mp3"
    }
  ]
}
```

### 3.2 规则

- 导出按时间顺序包含**全部**片段（含 low_confidence 与 non_speech，与页面“从上到下连续”一致）。
- 需求要求的三个核心字段映射：说话人 ID → `speaker_id`（及 `speaker_display_name`）；ASR 内容 → `text`；片段音频文件名 → `audio_file`（片段文件名 basename，如 `seg_0001.mp3`；完整路径可由 `kind`/`speaker_id` 推得，不写入导出文件）。本 JSON 仅包含元数据与文件名，不打包音频文件。
- 导出字段不含 `audio_url`、`confidence`、`gain_db` 等运行时信息（可保留 `kind` 供下游过滤；如需要完整数据可另提供 `verbose=true` 参数附带完整字段——可选，不默认）。
- 导出为导出时 `result.json` 的快照；之后编辑不影响已导出文件。
- `GET /api/tasks/{id}/exports/{filename}` 下载时校验 `filename` 匹配 `export_[0-9]{8}_[0-9]{6}\.json` 且位于 `exports/` 内。
- JSON schema 作为对外契约（需求 I9），任何字段变更需升 `schema_version` 并同步本文档。

## 4. 一致性校验（后端 service 提供）

`result.validate()`（在 finalize、PATCH、重处理后调用，也可用于测试）：

- 连续性不变量（见 §1.1）；
- `audio_file` 存在；
- `speaker_id` 非空时在 `speakers` 中存在；
- 每个 speaker 的 `segment_count` 与片段统计一致；
- `audio_url` 能解析到存在的文件。

失败时记录告警（不阻塞用户编辑；若因磁盘文件被外部删除则仍返回数据，前端播放时提示缺失）。

## 5. 版本与演进

- `schema_version` 当前为 1；读取旧版本时由 `migrate()` 处理（暂无）。
- `result.json` 内保留 `pipeline_config` 快照，模型/阈值变更不影响既有任务结果。
