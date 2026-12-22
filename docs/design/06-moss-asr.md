# 06 MOSS-ASR 方案与任务选项

## 1. 任务级选项

上传时用 multipart 提交布尔选项及 `asr_engine`（默认 `funasr`，可选 `moss`），保存至 `task.json.options`。

| 效果 | 预处理 | 后处理 | 网页默认 |
|---|---|---|---|
| 降噪 + 人声增强 | `pre_enhance` | `post_enhance` | 开 / 开 |
| 超分 | `pre_sr` | `post_sr` | 关 / 开 |
| 响度归一 | `pre_loudness` | `post_loudness` | 关 / 开 |

- 前端把已选预处理的对应后处理勾选并锁定。后端逐项取逻辑或保存后处理有效值。首轮与手动识别用整轨预处理结果，切片只执行后处理勾选且整轨未执行的步骤。上传兼容 `enhance` 作为 `pre_enhance` 的别名，均省略时按 profile 默认。旧任务按原开关解释。
- MOSS 未识别片段的固定补跑独立于两组开关，详见 §2.7。
- 选项只影响新任务；任务创建后不可修改（重试/续跑沿用创建时的选项）。
- 两种 ASR 方案输出同一份 `work/asr_raw.json` 结构与同一套 `segments` 契约（`start_ms/end_ms/speaker_id/text/confidence`），下游 contiguity / split / finalize / 编辑 / 重处理 / 导出全部复用（§2.5）。
- 阶段产物指纹（`manifest.json`）与 `result.json.pipeline_config` 包含选项（`enhance.enabled` 为生效值、`asr.engine`），选项不同不会错误复用旧阶段产物。

## 2. MOSS-ASR（asr_engine = moss）

### 2.1 输入

- 整轨按降噪增强、超分、响度归一的顺序执行已选步骤，全关时使用原音。识别用最终音轨的 16 kHz 单声道副本，切片保留整轨处理后的采样率。

### 2.2 分块

- 配置：`moss.chunk_ms`（默认 `300000`，5 分钟）、`moss.overlap_ms`（默认 `10000`，10 秒）。
- 分块规则（覆盖 `[0, duration_ms]`，相邻块重叠 `overlap_ms`）：
  1. 第 0 块 `[0, min(chunk_ms, D))`。
  2. 若块尾到 `D` 的剩余长度 `<= overlap_ms`，把块尾延长到 `D` 并结束（吸收过短尾巴）。
  3. 否则下一块起点 = 下一块起点 = 上一块终点 − `overlap_ms`，终点 = min(起点 + `chunk_ms`, D)，重复。
  - `D <= chunk_ms` 时只有一块（无参考音频、无重叠合并）。
  - 示例：`D = 600 s` → `[0, 300 s]`、`[290 s, 600 s]`（重叠 `[290, 300]` = 10 s）。
- 每块合成一个 16 kHz 单声道 WAV：参考音频前缀（§2.3）+ 该块音频（取自 `audio_moss_16k.wav` 的 `[start_ms, end_ms)`）。

### 2.3 参考音频（跨块说话人一致）

MOSS 一次只能接收一段音频（单 prompt 单 audio），跨块说话人编号通过「上一块选出的参考音频拼在下一块开头 + 提示词指定编号」对齐。

- 参考音频来源：第 k 块转写完成后，立即按该块结果里每个全局说话人，从输入音频中切出其**一句完整句子**（该句的 `start_ms..end_ms`）作为参考音频：
  - 选句规则：取该说话人在本块的完整句子（`text` 非空）；优先时长最长且 `<= moss.reference.max_sentence_ms`（默认 10000 ms）的一句；若都超过，取最短一句。切取时按句边界叮齐（`start_ms` 向前、`end_ms` 向后各留 `moss.reference.edge_pad_ms`（默认 100 ms）上下文，不超过音频范围）。
  - 每个全局说话人只保存一份参考音频（首次出现时选定后不再替换）；存 `work/moss/refs/<speaker_id>.wav`；来源句与时长记 `work/moss/refs/meta.json`。
- 参考音频前缀（第 k ≥ 1 块）：
  - 按全局说话人顺序（`speaker_0, speaker_1, …`）拼接：每个说话人的参考句后跟 `moss.reference.gap_ms`（默认 3000 ms）静音（最后一个参考句后同样带这段静音）；即相邻说话人的参考音频之间间隔 3 s 静音。
  - 总时长向上取整到 `moss.reference.pad_multiple_ms`（默认 5000 ms）的倍数（不足补静音），记 `ref_total_ms`；5 秒级凑整便于时间轴换算。
  - 前缀拼接完成后为**连续单段 WAV**（参考句 + 静音间隙 + 补齐静音），后接该块音频，送入 MOSS 的是一整段单声道 16 kHz WAV。每块的前缀总时长、参考说话人顺序记录在 `work/moss/chunk_meta.json`。
- 第 k ≥ 1 块提示词：**只用默认转写提示词，不追加任何指令**（`moss.reference.prompt_suffix` 默认空串）：
  - 实测模型会照常输出 `[start][Sxx]text[end]`，并把参考前缀按顺序转写、标成 S01、S02…（参考句也带编号），后续语音沿用同一编号（与全局说话人映射一致）；参考前缀的转写结果由后处理按 `ref_total_ms` 丢弃。
  - 长指令（“沿用编号 / 不要转写 / 忽略参考”等）会让模型丢掉时间戳格式，vLLM `diarized_json` 解析返回 400 `Model output did not contain a valid diarized transcript`；因此不写“跳过”类提示词。
  - 参考段内部产生的转写段一律丢弃：`end <= ref_total_ms` 丢弃；跨边界段（`start < ref_total_ms < end`）裁剪前缀部分、保留真实语音。
- 全局说话人映射：
  - 第 0 块（无参考）：MOSS 输出的 `Sxx` 按首次出现顺序映射为 `speaker_0, speaker_1, …`，并按此顺序建立参考池。
  - 第 k ≥ 1 块（参考前缀依次覆盖前 N 个全局说话人）：MOSS 返回的 `S01..S0N` 映射到参考池第 1..N 个全局说话人；`S0(N+1)` 及以后标签视为新说话人，按首次出现顺序追加全局编号并加入参考池供后续块使用。
  - 输出 `speaker_id` 统一为 `speaker_{i}`（与 FunASR 方案一致）。

### 2.4 时间轴换算与跨块合并

- 第 k 块模型返回的时间戳（秒，相对送入的合成音频）换算：`t_global_ms = chunk.start_ms + (t_ms − ref_total_ms)`（第 0 块 `ref_total_ms = 0`）。
- 合并（按块顺序）：
  1. 相邻块重叠窗口 `W_k = [chunk_{k+1}.start_ms, chunk_k.end_ms]`，中点 `mid_k = (chunk_{k+1}.start_ms + chunk_k.end_ms) / 2`。
  2. 归属：`chunk_k` 只保留 `start_ms < mid_k` 的段；`chunk_{k+1}` 只保留 `start_ms >= mid_k` 的段（每段只归属一块）。
  3. 截断修补：若 `chunk_k` 末段贴到块尾（`end_ms >= chunk_k.end_ms`，被截断），且 `chunk_{k+1}` 存在同起始（差 ≤ 500 ms）或文本为其前缀且更完整的段，则丢弃截断段、保留后一块完整段。
  4. 相同起点（±200 ms）且文本相同的重复段去重。
  5. 按 `start_ms` 升序（`end_ms` 次之）。
- 合并后段落之间有间隙（静音/背景声），也可能有少量重叠；重叠在 contiguity 阶段按既有规则裁剪。**以 MOSS 切分为准**：`moss` 分支不做桥接（`bridge_gap_ms`）、句内拆句、共享边界能量吸附（`boundary_refine`）；不产生 `low_confidence`（MOSS 无置信度，`confidence = null`）。

### 2.5 与 VAD+ASR 产物对齐

- `work/asr_raw.json` 结构同 01 §8.1：`sentences: [{raw_id, text, start_ms, end_ms, speaker_id, confidence}]`、`vad_regions: []`。
- contiguity：用合并后的 `sentences` 生成连续时间轴——间隙补 `non_speech`（`speaker_id=null`、`text=""`），`min_non_speech_ms` 以内的小间隙并入相邻段；连续时间轴不变量、`segment_id` 规则、`split` 切分/逐片段升采样/响度归一/MP3 编码、`finalize`、编辑、导出、`result.json` 字段全部与 VAD+ASR 方案一致。
- `pipeline_config.asr.engine = "moss"`，`asr.model = "moss-transcribe-diarize"`。

### 2.6 中间产物

```text
work/moss/
  audio_moss_16k.wav          # MOSS 输入源（16 kHz 单声道）
  chunks/chunk_0000.wav ...   # 送入 vLLM 的合成音频（含参考前缀）
  responses/chunk_0000.json ...  # vLLM 原始响应（排查用）
  refs/<speaker_id>.wav       # 参考音频（每全局说话人一句）
  refs/meta.json              # 参考句来源/时长
  chunk_meta.json             # 每块：start/end/ref_total_ms/参考说话人顺序/请求参数
```

合并后的归一化句子写 `work/asr_raw.json`（与 FunASR 方案同名同结构）。

### 2.7 未判定说话人的片段补识别

- 在连续化后、分配片段 ID 前扫描一次首轮时间轴。仅处理 `speaker_id=null` 且时长至少为 `moss.recovery.min_ms`（默认 500 ms）的片段。首轮 `enhance` 开关只影响整轨增强。
- 按原始时间从降噪前的 WAV 取样，按管线增强分块和重叠配置处理。按共享配置 `split.speaker_gain` 对各块按峰值放大，目标 `peak_dbfs=-1`，最多增加 `max_gain_db=24` dB，不衰减已超过目标的信号。交给当前 profile 的 ClearerVoice 增强模型去噪，交叉淡化后以 16 kHz 送入 MOSS。
- 增强后按首轮时间顺序合并，正文上限为 300 秒与 `moss.chunk_ms` 中较小者。首段从 0 开始，后续片段从上一段结束至少 1 秒后的第一个整数秒开始，中间补零。放不下就另开一批，单段超长时独立使用首轮分块逻辑。说话人参考前缀额外添加，每批更新参考池。
- 去掉参考前缀后，丢弃纯填充区间的识别结果。只与一个片段相交的句子裁到该片段边界，跨多个片段的句子不参与参考映射，涉及的片段使用各自的增强音频单独重试。整批识别失败时逐段回退。各片段独立连续化，按“原始起点 + 批内时间 − 批内起点”还原到原始录音。新空隙不递归处理。
- 补出的语音从处理后的 WAV 按局部时间切取，继续升采样、响度归一、编码。补跑不继承整轨音频，补出的语音视为已增强，按有效后处理选项执行超分和响度归一。首轮片段按 01 §9 处理。无有效结果、处理异常或超过片段数限制时保留原片段，异常写入任务事件。
- `work/asr_raw.json` 保留首轮结果。`work/moss/recovery/<首轮片段下标>/` 保存逐段增强音频和准备记录。`work/moss/recovery_batches/<首段下标>/` 保存合并音频、分块、响应、参考音频和 `layout.json`，单独重试写入其下的 `retry_<片段下标>/`。重试复用首轮结果时，先兼容旧版连续完成的单块逐段响应，再按批校验布局、增强音频和参考上下文，复用已完成的单块响应。切分重新执行，最终时间轴以 `result.json` 为准。

## 3. vLLM 服务生命周期（moss 引擎）

- 配置 `moss.vllm`：`base_url`（默认 `http://127.0.0.1:8898`）、`served_model_name`（`moss-transcribe-diarize`）、`model_dir`（默认 `data/models/moss-transcribe-diarize`）、`max_model_len: 16384`、`gpu_memory_utilization: 0.55`、`max_num_seqs: 1`、`audio_limit_samples: 160000`（`--limit-mm-per-prompt '{"audio":{"count":1,"length":160000}}'`）、`request_timeout_s: 600`、`startup_timeout_s: 300`；`vllm_bin` 默认 `<sys.prefix>/Scripts/vllm.exe`（Windows）/`<sys.prefix>/bin/vllm`。
- 启动环境：Windows 需 `PYTHONUTF8=1`、`PYTHONIOENCODING=utf-8`、`VLLM_CUDART_SO_PATH=<site-packages>/nvidia/cu13/bin/x86_64/cudart64_13.dll`（配置 `moss.vllm.cudart_path` 可覆盖）；子进程独立进程组启动，日志写 `data/logs/vllm.log`；`GET /health` 返回 200 为就绪。
- 生命周期规则（`backend/services/vllm_server.py`，进程内单例 + `data/vllm_server.json` 记录 pid/base_url）：
  1. **MOSS 任务开始执行时**：服务未运行 → 自动拉起并等待就绪；已运行 → 复用。
  2. 主任务补识别完成后，进入片段后处理前停止当前工作区管理的 vLLM，释放显存。若另有操作正在使用该服务，或服务由外部启动，则跳过。下次识别按需加载。
  3. 前端「停止 vLLM 服务」按钮 → `POST /api/moss/stop` 手动销毁。
  4. **方案切换**：开始执行 `asr_engine=funasr` 的任务时，若 vLLM 服务在运行 → 先销毁服务（释放显存）再执行 FunASR 管线（worker 串行执行，切换后的 FunASR 任务执行前完成销毁）。
  5. 有 MOSS 任务（主流程或重处理 operation）正在运行时，`POST /api/moss/stop` 返回 409 `moss_busy`。
  6. 后端启动时按 `data/vllm_server.json` + `/health` 对账：进程存活且健康 → running；否则清理为 stopped。
  7. 后端退出（lifespan shutdown）时尽力停止子进程，避免孤儿进程占显存。
- API：
  - `GET /api/moss/status` → `{state: "stopped"|"starting"|"running"|"stopping", base_url, pid, model, error}`
  - `POST /api/moss/stop` → 202 `{state: "stopping"}`，停止后 `state="stopped"`（终止子进程树）。
- 8GB 显存注意，补识别期间仍需同时容纳 vLLM 和降噪模型。`gpu_memory_utilization` 默认取 0.55。后处理的动态批量策略见 01 §9.3。

## 4. 片段重处理（moss 引擎任务）

- 编辑页重处理沿用 01 §10：切任务预处理音轨 → 识别 → 依 01 §9 单独处理输出音频 → 回写。
- ASR 步骤：任务 `asr_engine=moss` 时送 MOSS（单段音频、默认提示词、不带参考音频；vLLM 服务未运行则自动拉起）；返回各段文本按标点/空格拼接作为该片段 `text`，`confidence=null`，`kind` 按文本是否为空判定（有文本 `speech`，空文本 `non_speech`，不产生 `low_confidence`）；沿用原 `speaker_id`（不重跑说话人识别）。
- 显存：重处理期间不加载 FunASR；升采样 SR 的显存说明同 §3。

## 5. 失败与重试

- vLLM 启动失败/超时、请求失败（非 200/超时）、响应解析失败 → `asr` 阶段失败，任务 `failed`，`progress.error` 带原因（`moss_start_failed` / `moss_request_failed` / `moss_parse_failed`），保留已完成的 chunk 响应文件；`retry` 重跑 MOSS ASR 阶段（服务未起会重新拉起）。
- 假模型模式 `AIVLOG_FAKE_MODELS=1`：MOSS 客户端替换为确定性假实现（按块生成固定分段，并按参考音频偏移与说话人映射规则处理），不启动 vLLM，用于无 GPU 测试。
