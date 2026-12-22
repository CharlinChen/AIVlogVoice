# 01 音频处理管线

本文定义从原始音频到成品片段（及片段级重处理）的所有处理阶段、参数、边界与失败处理。
所有时间单位为毫秒（ms）；所有时间戳最终映射回**原始音频时间轴**。

## 1. 管线总览

> 任务级选项：`enhance`（预处理/降噪开关）与 `asr_engine`（`funasr` = 本文 VAD+ASR 方案 / `moss` = MOSS-ASR 方案）见 `06-moss-asr.md` §1。`enhance=false` 时跳过 Stage 2，后续使用 `audio_original_16k.wav`；`asr_engine=moss` 时 Stage 3 改用 MOSS-ASR（06 §2），在连续化后对未判定说话人的片段执行一次放大、降噪与补识别（06 §2.7），随后共用切分、编码与导出流程。

```text
原始音频（original/，任何 ffmpeg 可读格式）
  │
  ▼ Stage 1 preprocess
  ├─ ffprobe 读取音轨信息（时长、采样率、声道）
  ├─ 保留原始文件（不改动）
  └─ 生成 work/audio_original_16k.wav（单声道 16k PCM s16le）
  │
  ▼ Stage 2 enhance（降噪 / 人声增强，ClearerVoice；任务选项 enhance=false 时跳过）
  └─ work/audio_enhanced_16k.wav（采样率由模型决定，已记录）
  │
  ▼ Stage 3 asr（ASR 方案二选一：asr_engine=funasr 或 moss）
  └─ 原始句子列表（text, start_ms, end_ms, speaker_id；FunASR 方案另含 spk/置信度）
  │
  ▼ Stage 4 normalize
  └─ 归一化 Segment 列表（时间回到原时间轴、单位 ms、字段兼容、非法过滤）
  │
  ▼ Stage 5 contiguity
  ├─ 句内大静音拆分（VAD 静音间隙）
  ├─ 连续时间轴 Segment 列表（补 non_speech / 标 low_confidence）
  └─ 共享边界声学吸附（能量谷底）
  │
  ▼ Stage 6 split
  ├─ 按片段 start/end 从 16k 增强（或原始）音频切出
  ├─ 每片段：升采样 16k→48k（MossFormer2_SR_48K；失败降级重采样）
  ├─ 每片段：响度归一（增益 + 限幅）、MP3 编码（DVD 质量 48kHz）
  └─ 落盘 output/speakers/<speaker_id>/<segment_id>.mp3 或 output/non_speech/
  │
  ▼ Stage 7 finalize
  └─ 写 result.json，status=done
```

阶段拆分原因：增强只做一次全量处理（提高 VAD/ASR 准确性），切片时按时间裁切；**升采样（超分）不是 ASR 前置步骤**——ASR 用 16 kHz 增强音频识别，升采样 48 kHz 放到输出阶段**逐片段**做（`MossFormer2_SR_48K`），保证成品 MP3 为 48 kHz 宽带音频。片段级重处理（§10）只对说话人片段走增强、其余片段跳过增强，升采样统一在编码前做。

## 2. 输入音频与预处理（preprocess）

### 2.1 输入约束

- 支持任意 ffmpeg 可解码的音频文件（wav/mp3/m4a/aac/flac/ogg；如上传视频文件则只取首条音轨 `-map 0:a:0`，需求虽为音频但容错处理）。
- 上传校验：解码成功且存在音轨、时长 > 0；否则任务 `failed` 并返回原因。
- 时长无硬上限；工作区必须剩余足够磁盘空间（估算见 `02` §3.2）。

### 2.2 预处理命令

```bash
# 读取元信息
ffprobe -v error -show_entries format=duration:stream=codec_type,sample_rate,channels,start_time -of json <original>

# 生成 16k 单声道 WAV（ASR / 增强输入）
ffmpeg -y -i <original> -vn -map 0:a:0 -ac 1 -ar 16000 -c:a pcm_s16le work/audio_original_16k.wav
```

- 48k 原始文件仅在需要 48k 质量增强（`MossFormer2_SE_48K`）时生成 `work/audio_original_48k.wav`；若增强/超分链路最终输出 48k，则由增强/超分阶段输出 48k，不再重复重采样。
- 记录 `audio_start_ms = round(start_time * 1000)`（默认 0 或负值按 0 处理并记日志）；`audio_duration_ms = round(duration * 1000)`。
- 不做裁剪（裁剪会引入偏移映射复杂度）；若未来裁剪，必须在配置里记 `crop_offset_ms` 并加到最终时间戳上。

### 2.3 预处理输出

```json
{
  "audio_duration_ms": 7300000,
  "source_sample_rate": 48000,
  "source_channels": 2,
  "model_input_16k": "work/audio_original_16k.wav"
}
```

## 3. 分段推理与偏移合并（offsets.py）

长音频（≥2h）在任何模型环节都采用分块推理。规则：

- 分块大小 `chunk_ms`（默认 30000）、重叠 `overlap_ms`（默认 1000），由配置给出。
- 第 k 块输入区间为 `[k*(chunk_ms-overlap_ms), min(k*(chunk_ms-overlap_ms)+chunk_ms, duration)]`。
- 对**逐样本输出**（增强、超分）：按所属原始区间拼接，重叠区用交叉淡入淡出（线性权重）消除接缝；输出总长度必须等于原始总长度，否则记 error 并按原始长度截断/补零并标记 `length_mismatch`（时间戳仍按原始时间轴，不假定模型输出长度天然一致，参考方案 §4.2/§6.3）。
- 对**片段级输出**（ASR）：每块结果的时间戳加回块起点偏移 `offset_ms`，再丢弃落在重叠区上沿、且起始时间小于重叠区中点的近似重复片段（去重阈值 `dedupe_window_ms` 可配）。
- 所有偏移计算封装在 `offsets.py`，禁止在业务层手写加法。

## 4. 降噪 / 人声增强（enhance）

- 适配层：`pipeline/models.py::get_enhancer(profile)` 返回 ClearerVoice 实例。
- 调用（按 ClearerVoice Python API）：

```python
from clearvoice import ClearVoice
enhancer = ClearVoice(task="speech_enhancement", model_names=[cfg.enhance.model])
output = enhancer(input_path=chunk_wav, online_write=False)
enhancer.write(output, output_path=chunk_out)
```

- 模型可配置（`configs/*.yaml` 的 `enhance.model`），典型候选：

| 配置值 | 采样率 | 说明 |
|---|---|---|
| `FRCRN_SE_16K` | 16k | 轻量，优先作为默认降噪 |
| `MossFormer2_SE_48K` | 48k | 全频带增强（输入先转 48k） |
| `MossFormerGAN_SE_16K` | 16k | 备选对比 |

- 分块执行：按 §3 分块，逐块读 WAV → 推理 → 写临时块；合并交叉淡入淡出。块数很多时逐块写盘避免 OOM。
- 输出命名：`work/audio_enhanced.wav`（采样率 = 增强模型输出采样率，写入 `manifest.json`）。
- 若 `enhance.enabled=false`，跳过该阶段，后续使用 `audio_original_16k.wav`（便于做原始/增强对照，参考方案 §4.2）。
- 失败处理：单块失败重试 1 次；仍失败则阶段失败，任务 `failed`，保留已产出文件。

## 5. 频谱超分 / 输出升采样（super_resolution.py）

- 作用：把 16 kHz 片段音频升采样为 48 kHz 宽带音频（提升高频细节、使成品 MP3 为 48 kHz 宽带），对应需求中“超分”的频谱部分；响度部分见 §6。
- **执行位置**：预处理勾选超分时按块处理整轨，未勾选时按后处理选项逐片段执行。ASR 使用 16 kHz 副本，避免对每段重复加载模型（主流程只加载一次模型并由 worker 串行使用 GPU）。
- **仅对说话人片段**（`speaker_id` 非空）执行超分：非说话人片段（`non_speech` / 无说话人的 `low_confidence`）不做超分也不重采样，按 16 kHz 直接响度归一（默认跳过）并编码 MP3（`encode_mp3(sample_rate=16000)`）。说话人片段的成品 MP3 为 48 kHz（超分失败时降级重采样 48k）。
- 适配层：ClearerVoice 的 `task="speech_super_resolution"`；模型名/输入输出采样率走配置 `sr.model`（默认 `MossFormer2_SR_48K`）、`sr.input_sr`（16000）、`sr.output_sr`（48000）。
- 开关：`sr.enabled`（默认 `true`）。为 `false` 时输出阶段直接以 ffmpeg 重采样到 48 kHz（不加载 SR 模型），片段编码逻辑不变。
- 逻辑：`splitter.render_segment_audio()` 对切出的 16 kHz 片段调用 `superresolve_file()`，成功后做响度归一 → MP3 编码；**单片段 SR 失败**时记录 `sr_skipped` 事件并降级为 ffmpeg 重采样到 48 kHz（不阻塞任务，成品仍为 48 kHz）。
- `super_resolution.py::run_super_resolution()`（整条音频分块超分 runner）不再属于主流程阶段，仅保留供离线/CLI 使用。

## 6. 响度归一（loudness.py）

需求“说话人距离不一致，自适应把声音小的放大音量”：对**每个片段**独立做响度归一，而非整条全局归一。

算法：

1. 测量片段响度：`ffmpeg -i seg.wav -af ebur128=peak=true -f null -` 解析 `I`（积分响度 LUFS）与 `Peak`（dBFS）；或使用 `loudnorm` 第一遍 pass 获取 `input_i/input_tp/input_lra`。空/近静音（`input_i <= silence_lufs`，默认 -60 LUFS）跳过增益。
2. 计算增益：`gain_db = target_lufs - measured_lufs`，裁剪到 `[min_gain_db, max_gain_db]`（默认 -12 ~ +18 dB，避免过度放大底噪）。
3. 限幅：施加增益后峰值不得超过 `peak_limit_db`（默认 -1.0 dBFS）；必要时降低增益使 `measured_peak_db + gain_db <= peak_limit_db`（或使用 `alimiter` 滤镜）。
4. 应用：`ffmpeg -af "volume=<gain_db>dB,alimiter=limit=<0.891>"`（0.891 ≈ -1 dBFS）。
5. 记录：片段 `gain_db` 与 `measured_lufs` 写入 `result.json`，便于排查。

控制选项：全局开关 `loudness.enabled`（默认开）、`loudness.target_lufs`（默认 -16LUFS，适配人声/短视频平台；可配）、`loudness.min_gain_db`、`loudness.max_gain_db`、`loudness.peak_limit_db`、`loudness.silence_lufs`。

说明：对 `non_speech` 片段默认不做增益（避免放大底噪与静音段爆音），可配 `loudness.apply_to_non_speech=false`。

## 7. ASR（asr.py）

ASR 方案由任务选项 `asr_engine` 决定：`funasr` 为本文 §7 的 FunASR VAD+ASR 方案；`moss` 为 `06-moss-asr.md` §2 的 MOSS-ASR 方案（5 分钟分块 + 参考音频跨块说话人对齐 + vLLM 服务）。两方案输出同一份归一化句子结构（§8.1）。

### 7.1 FunASR 调用

```python
from funasr import AutoModel
model = AutoModel(
    model=cfg.asr.model,               # paraformer-zh
    vad_model=cfg.asr.vad_model,       # fsmn-vad
    punc_model=cfg.asr.punc_model,     # ct-punc
    spk_model=cfg.asr.spk_model,       # cam++
    spk_mode="punc_segment",
    max_num_spks=cfg.asr.max_num_spks, # 默认 8
    device=cfg.asr.device,             # cuda:0
)
results = model.generate(
    input=asr_input_path,              # 增强/超分输出，需 16k 单声道；若当前为 48k 先重采样到 16k
    batch_size_s=cfg.asr.batch_size_s, # 默认 300（秒），按显存调
    sentence_timestamp=True,
    return_spk_res=True,
)
```

- 输入选择：`cfg.asr.input_source`（`"enhanced"` 默认 / `"original"`），用于原始/增强对照验证。
- 长音频：FunASR 内部基于 VAD 切分与批处理；若配置要求外层再分块（超大文件、显存不足），按 §3 分块调用并合并 `sentence_info`（偏移加回、重叠去重）。
- **长音频说话人聚类（分块谱聚类）**：FunASR `ClusterBackend` 在 embedding 数量 ≥ 2048 时切换到 UMAP+HDBSCAN 分支，超长音频（如 90 分钟以上、数千句）会塌缩成单一说话人（实测 4081 个 embedding 中 4060 个被归为 speaker_0）。`ModelCache.funasr` 在加载带 `spk_model` 的 `AutoModel` 后将其 `cb_model` 替换为 `pipeline/speaker_cluster.py::ChunkedSpeakerCluster`：
  1. 将全部 embedding 按 `asr.spk_chunk_size`（默认 2048）分段，每段独立做谱聚类（每段 embedding 数 < 2048，走原谱聚类路径，不触发 UMAP）；
  2. 每段每个本地说话人均匀抽样至多 `asr.spk_cluster_samples`（默认 10）个 embedding，汇总全部样本做第二次谱聚类，建立「(段, 本地说话人) → 全局说话人」对应关系（多数投票）；
  3. 将每段本地标签映射为全局标签并按首次出现重编号为 `speaker_0..K-1`；总 embedding 数 ≤ `spk_chunk_size` 时直接走 FunASR 原路径（保持小文件行为一致）。
  该聚类与 FunASR 的 `spk_embedding` 来自同一模型（`cam++`），说话人编号语义不变（当前任务内匿名、从 0 起）。
- 已知约束（参考方案 §3.2）：配置 `spk_model` 时必须配置 `vad_model`；说话人 ID 只在当前任务内有效，匿名。
- 模型加载失败 → 重试一次 → 失败则任务失败（ASR 为核心输出，不允许静默跳过）。

### 7.2 原始结果字段兼容

`results[i]["sentence_info"]` 每项字段：`start`（ms）、`end`（ms）、`text` 或 `sentence`、`spk`（int 或缺失）。归一化规则：

- `text = item.get("text") or item.get("sentence") or ""`
- `speaker = f"speaker_{spk}"` 若 `spk` 为非负整数；缺失/负数 → `None`
- 保留 `raw_spk` 到调试字段不进入前端

## 8. 归一化与时间轴连续化（normalize / contiguity）

### 8.1 归一化（Stage 5）

对每个原始句子：

1. 时间：`start_ms = clamp(start + audio_start_ms)`、`end_ms = clamp(end + audio_start_ms)` 到 `[0, audio_duration_ms]`。
2. 非法过滤：`end_ms <= start_ms` 的丢弃或修正（若 `end < start` 交换；若为 0 长则丢弃）；`start_ms == end_ms == 0` 且文本为空的丢弃；空白文本 → `text=""` 标记。
3. `kind` 初判：`text.strip()` 非空 → `speech`；空文本 → 待 contiguity 阶段定 `low_confidence`/`non_speech`。
4. 置信度：`confidence` 若 FunASR 返回（部分版本含 `confidence`/`score`），归一化到 `[0,1]`；缺省 `None`。低于 `asr.low_confidence_threshold`（默认 0.5，可配；模型不返回则该规则不触发）的 `speech` 片段在 contiguity 阶段改标 `low_confidence`。
5. `segment_id` 暂不赋值（按时间排序后统一生成），保留原序号用于调试。

### 8.2 连续时间轴（Stage 6）

> MOSS-ASR 方案（`asr_engine=moss`）以 MOSS 切分为准：不做 §8.2 的 bridge_gap 桥接（`bridge_gap_ms`）、§7 句内拆句与 §8.3 边界声学吸附（`boundary_refine_enabled`）；仅按本节的间隙规则补 `non_speech` 并保证连续时间轴不变量（详见 `06-moss-asr.md` §2.4、§2.5）。`asr_engine=funasr` 时本节规则不变。

目标：Segment 列表满足以下不变量——

- 第 i+1 段 `start_ms ==` 第 i 段 `end_ms`（除浮点取整导致的 1ms 误差，取整统一用 `round`，重叠 ≤ `max_overlap_merge_ms` 直接修正）
- 首段 `start_ms == 0`，末段 `end_ms == audio_duration_ms`
- 按 `start_ms` 严格升序

算法：

1. 将归一化后的片段按 `start_ms` 排序。丢弃完全被另段包含（时间范围相同、文本相同）的重复段。
2. 设置合并阈值 `contiguity.bridge_gap_ms`（默认 800ms；短停顿不单独成段以控制片段总数）：相邻两 ASR 片段间隙 `< bridge_gap_ms` 时直接紧贴（前段 end = 后段 start 的中点分配，或整体延长前段到后段 start：采用“中点分配”，即 gap 一半并入前段、一半并入后段；记入 `result` 的 `timeline_notes`）。
3. 间隙 `>= bridge_gap_ms`：生成 `non_speech` 片段覆盖该间隙（`speaker_id=null`、`text=""`、无增益、标记 `kind="non_speech"`）。若该间隙内有 VAD 检测到的语音（可另跑一次 `fsmn-vad` 或在 ASR 阶段保留 VAD 区间）但 ASR 无文本，则标记 `kind="low_confidence"`（疑似有语音但未识别出文本）。
4. 尾部：末段 `end_ms < duration` 时追加 `non_speech` 片段补到 `duration`；首段 `start_ms > 0` 时前置 `non_speech` 补到 0。
5. 顺序重新生成 `segment_id`：`seg_{序号:04d}`（按时间顺序），原有 `raw_id` 可保留在调试信息中。
6. 相邻同说话人片段：**不合并**（保持原始句子边界，参考方案 §5）；前端可视觉连续展示。

合并阈值、`non_speech` 最短时长（默认 100ms：更短的间隙直接并入相邻片段而非单独成段）均为配置项。

### 8.3 片段字段最终确定

| 字段 | 规则 |
|---|---|
| `kind` | `speech` / `low_confidence` / `non_speech` |
| `speaker_id` | `speaker_N`（N 为 FunASR 聚类编号）/ `null`（non_speech 或无说话人） |
| `text` | ASR 文本（含标点）；non_speech 为空字符串 |
| `confidence` | 0~1 或 null |
| `gain_db` | 响度归一计算值；non_speech 默认 0 |
| `audio_file` | 相对工作区路径 |

## 9. 片段切分与输出（splitter.py）

### 9.1 切分源

新任务从预处理后的全采样率音轨切片。没有预处理时使用原始单声道 WAV。已在整轨执行的步骤由分段继承，后处理仅补做用户勾选且尚未完成的步骤（06 §1）。说话人片段若需后处理增强，先按 `split.speaker_gain` 放大，再做降噪增强；超分使用 MossFormer2，未选超分时仍按成品编码采样率普通重采样；未选响度归一时直接编码。无说话人片段沿用原有策略，不额外做语音增强或超分，响度归一由 `apply_to_non_speech` 控制。补跑片段按 06 §2.7 处理。

切取命令使用精确时间：

```bash
ffmpeg -y -ss <start_ms/1000> -to <end_ms/1000> -i <source_16k.wav> -ac 1 -ar 16000 -c:a pcm_s16le <seg_tmp.wav>
```

- 使用输入侧定位 `-ss` 前置于 `-i` 时帧级精度对 PCM WAV 足够精确；切取后再按 `end_ms-start_ms` 校验长度，偏差超过 20ms 时改用 `atrim` 滤镜按样本裁剪。

### 9.2 每片段处理顺序

1. **升采样**（§5，`sr.enabled=true` 且 `speaker_id` 非空时）：16 kHz 片段 → MossFormer2_SR_48K → 48 kHz WAV；失败/关闭时 ffmpeg 重采样到 48 kHz。**非说话人片段跳过升采样与重采样**，保持 16 kHz。
2. 响度归一（§6）得到 `gain_db` 与处理后 WAV（说话人片段在 48 kHz 上、非说话人片段在 16 kHz 上测量/施加）。
3. MP3 编码（DVD 质量）：

```bash
# 说话人片段（48 kHz）
ffmpeg -y -i <seg_processed_48k.wav> -c:a libmp3lame -q:a 4 -ar 48000 <out.mp3>
# 非说话人片段（16 kHz，未升采样）
ffmpeg -y -i <seg_processed_16k.wav> -c:a libmp3lame -q:a 4 -ar 16000 <out.mp3>
```

- `-q:a 4` 为 LAME VBR 的“DVD 质量”档（平均约 165 kbps，48kHz 立体声/单声道均适用）。参数放配置 `encode.lame_q`。
- 输出路径：`output/speakers/<speaker_id>/<segment_id>.mp3`（`speaker_id` 为 `null` 时：`kind=="non_speech"` → `output/non_speech/<segment_id>.mp3`；`kind=="low_confidence"` 且有 speaker → 仍放该 speaker 目录，无 speaker 放 `output/non_speech/`）。目录自动创建。

### 9.3 并发与性能

- 后处理的切片、响度归一、MP3 编码和无说话人片段共用 CPU 线程池（`split.concurrency`，默认 4）。待收集的编码任务最多为线程数的两倍。匹配采样率的短单声道 WAV 直接按采样位置读取。GPU 由主工作线程独占，计算顺序不改变片段 ID 和最终时间轴。
- 对启用新版处理选项的任务，FRCRN_SE_16K 按时长分组，≤3 秒、≤10 秒、≤30 秒分别最多 8、4、2 条。MossFormer2_SR_48K 只合并梅尔帧数一致的片段，≤3 秒和 ≤10 秒分别最多 4、2 条。超分保留原始重采样音频中不足一帧的尾部。已增强的补识别音频跳过降噪。超长片段、旧任务和不兼容模型使用逐段路径。批量失败时递归减半，最终逐段调用原接口。
- 每个 MP3 原子替换成功后，保存 `work/split_checkpoints/<segment_id>.json`。重试时逐段核对处理配置、来源路径和文件元数据、起止时间、说话人、输出大小和修改时间。命中时恢复响度统计和版本号，缺失或不匹配时重新生成。旧版未记录断点的 MP3 在重试时会重做。
- 逐段完成后更新内存进度（已完成片段数/总片段数），按 1% 粒度落盘。
- 片段总数上限 `split.max_segments`（默认 5000）防止异常数据导致磁盘爆炸；超限时合并过短 non_speech 并告警。

### 9.4 音频时长与偏移校验

- 最终每个片段文件时长与 `(end_ms-start_ms)` 偏差 > 50ms 时记录 `duration_mismatch` 告警到任务日志，不失败。

## 10. 片段编辑与局部重处理（reprocess.py）

### 10.1 编辑（改文本 / 改说话人）

不重新处理音频，仅更新 `result.json`：

- 修改 `text` / `speaker_id`：写字段、`edited=true`、`edited_at`。
- `speaker_id` 变为新值时：
  - 新值需符合 `speaker_N` 或用户自定义 ID（服务端规范化字符集 `[A-Za-z0-9_-]{1,32}`）；提供接口支持“新建说话人”与“重命名说话人”。
  - 若该片段已有 mp3 文件且目录不同：移动文件到新目录（`speakers/<new_id>/<segment_id>.mp3`），更新 `audio_file`、`speakers` 列表（新说话人加入；旧说话人若已无片段，是否保留在列表由 `speakers_keep_empty=false` 决定：保留但可隐藏）。
  - `non_speech` 片段被手动指定 speaker：保留 `kind`，移动文件到对应 speaker 目录。
- 修改后对 `speakers` 目录做一次一致性检查（文件存在）。

### 10.2 局部重处理（“切取到原始录音片段重新降噪和 ASR”）

触发：编辑页点击“重新处理该片段”，可微调 `start_ms/end_ms`（默认原片段边界）。后端校验：`0 <= start_ms < end_ms <= audio_duration_ms`、长度不超过 `reprocess.max_segment_ms`（默认 60000ms）、且新边界不得超出 `[原start_ms - reprocess.max_expand_ms, 原end_ms + reprocess.max_expand_ms]`（默认 5000ms），防止误改其他片段。

编辑页提交片段级选项时，后台从原始录音截取目标区间，依次执行选中的降噪增强、超分辨率和响度归一化。ASR 使用预处理结果的 16 kHz 单声道副本，按本次选择走 FunASR 或 MOSS。输出音频从预处理结果继续执行其余选中的后处理并编码为 MP3。音频、边界与新的 ASR 文本一起回写。

工作区可暂存说话人片段尾部的 100 ms 扩展。重处理成功后，扩展后的结束时间与后一无语音段的起点同步更新。余下无语音会重新切片，完全被占用时移除该无语音片段。

流程（独立的高优先级任务 `SegmentReprocessJob`，省略片段级选项的请求沿用任务处理链）：

1. **切片**：从任务预处理结果（旧任务用原文件）切出 `[start_ms, end_ms]` 到 `work/raw_segments/<segment_id>_orig.wav`（保留原始多声道/采样率）。可按配置向前后扩展 `reprocess.context_pad_ms`（默认 0）以给增强模型上下文，但输出/时间戳只取目标区间。
2. **转 16k**：生成单声道 16k WAV（ASR/增强输入）。
3. **增强**：新任务继承整轨处理结果。旧任务（§4 模型，单段直接推理）：**仅对说话人片段**（有 `speaker_id` 或文本非空/被判为 speech）执行；背景/非说话人片段（`non_speech`、无说话人的片段）跳过增强，直接对 16k 原始切片做 ASR。若 `enhance.enabled=false` 或任务选项 `enhance=false` 跳过。
4. **ASR**：**不运行说话人聚类**（不检查说话人、不改变聚类），沿用该片段原 `speaker_id`；调用 FunASR 时可不传 `spk_model`（仅 VAD+ASR+标点），用增强后（或跳过后原始）16k 单段音频识别，取文本与置信度；若识别出多个句子，文本按标点空格拼接，时间范围不超出原片段（取最早 start 与最晚 end 合并为一句）。任务选项 `asr_engine=moss` 时改走 MOSS-ASR（见 `06-moss-asr.md` §4）。
5. **升采样 + 响度归一 + MP3 编码**：按 §9 继承任务整轨处理并执行剩余后处理，覆盖原 `audio_file`（原子替换：写临时文件后 `os.replace`）。
6. **回写**：更新该 segment 的 `text`、`confidence`、`kind`（文本非空→`speech`；空且低置信→`low_confidence`/`non_speech` 判定规则见 §8）、`gain_db`、`reprocessed=true`、`reprocessed_at`、`audio_file`；`speaker_id` 默认保持原值（用户可在编辑页同时修改，随保存提交）。边界未变化时 `start_ms/end_ms` 不变。
7. **边界变化处理**：若用户修改了 `start_ms/end_ms`，重处理成功后将该片段边界更新为新值并修补相邻段以保持连续性不变量：新边界覆盖到的邻居片段被裁剪或删除，新边界未覆盖的残余时间范围生成或调整相邻 `non_speech` 片段（沿用原 `segment_id` 的部分节点，新增节点按时间顺序重排 `segment_id` 的序号并同步重命名/移动其 mp3 文件；受影响的邻居若只是被裁剪则保留其 `segment_id`）。`result.json` 校验不变量通过后才原子写入，否则整个操作回滚为失败。

- 并发控制：同一任务的编辑/重处理全部经工作区锁串行；重处理任务期间该 `segment_id` 锁定，重复提交返回 409。
- 重处理操作作为一条 `operation` 记录在 `progress.json`/任务列表，前端轮询 `GET /api/operations/{op_id}` 或 `GET /api/tasks/{id}` 中的 `operations` 取得进度与结果。
- 失败：阶段失败则 `operation.status=failed`，保留原 segment 数据与旧 mp3 不变（写临时文件，全部成功后再替换）。

## 11. 资源与性能预估

| 阶段 | GPU | 2h 音频预期（需实测校准） | 备注 |
|---|---|---|---|
| preprocess | 否 | 秒级~分钟级 | ffmpeg 磁盘 IO |
| enhance | 是 | 分块推理，主要耗时 | 显存取决于模型 |
| asr | 是 | 主要耗时（VAD+ASR+聚类） | `batch_size_s` 调显存 |
| split | 是（逐片段 SR） | 逐片段升采样与编码 | 每片段 MossFormer2_SR_48K（~0.3s/片段，模型缓存后）；`sr.enabled=false` 时纯 ffmpeg 可并发 |
| asr（moss） | 是（vLLM 常驻子进程） | 5 分钟分块逐块推理（10s 重叠） | 实测 5 分钟块 ~8~10s（RTX 4060 8GB），见 06 §2 |

- 模型驻留策略：worker 内 LRU 缓存（默认保留最近使用的 2 个 ClearerVoice 模型 + FunASR pipeline）；切换模型时释放旧模型 `torch.cuda.empty_cache()`。主流程模型使用顺序固定为 enhance → asr → split（逐片段 SR），同一任务内尽量减少切换。
- 大文件落盘：所有阶段产物写磁盘，不整段常驻内存。

## 12. 错误处理与可观测性

- 每阶段异常写入 `progress.json` 的 `error`（stage、message、时间）与后端日志（含 task_id、stage）。
- 阶段失败：任务 `failed`；保留已完成阶段的中间文件；`POST /api/tasks/{id}/retry` 从失败/中断处继续（检查各阶段产物是否存在且 `manifest.json` 标记完成，可跳过已完成阶段；若 stage 依赖配置变更则整阶段重跑）。
- `manifest.json`（work 目录）记录各阶段输出存在性与参数指纹（模型名、采样率、块配置），重试/重处理时用于判断产物可用性。
