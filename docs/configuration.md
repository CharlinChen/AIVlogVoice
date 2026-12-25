# 模型与配置

[返回首页](../README.md)

## 模型下载

模型**不需要手动下载**：首次运行任务时，`backend/pipeline/models.py` 的 `ModelCache` 会按需自动拉取到 `data/models/`（`storage.model_cache_dir`）。来源与仓库如下：

| 模型（配置名） | 配置位置 | 来源仓库 | 缓存目录 |
|---|---|---|---|
| `MossFormerGAN_SE_16K`（默认降噪/增强） | `profiles.<name>.enhance.model` | HuggingFace `alibabasglab/MossFormerGAN_SE_16K`（`snapshot_download`） | `data/models/clearvoice/checkpoints/MossFormerGAN_SE_16K/` |
| `FRCRN_SE_16K`（降噪/增强） | `profiles.<name>.enhance.model` | HuggingFace `alibabasglab/FRCRN_SE_16K`（`snapshot_download`） | `data/models/clearvoice/checkpoints/FRCRN_SE_16K/` |
| `MossFormer2_SR_48K`（升采样 16k→48k） | `profiles.<name>.sr.model` | HuggingFace `alibabasglab/MossFormer2_SR_48K` | `data/models/clearvoice/checkpoints/MossFormer2_SR_48K/` |
| `paraformer-zh`（ASR） | `profiles.<name>.asr.model` | ModelScope `iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` | `data/models/modelscope/models/iic--speech_seaco_paraformer_large_.../snapshots/master` |
| `fsmn-vad`（VAD） | `profiles.<name>.asr.vad_model` | ModelScope `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` | 同上（`modelscope/models/`） |
| `ct-punc`（标点） | `profiles.<name>.asr.punc_model` | ModelScope `iic/punc_ct-transformer_cn-en-common-vocab471067-large` | 同上 |
| `cam++`（说话人特征） | `profiles.<name>.asr.spk_model` | ModelScope `iic/speech_campplus_sv_zh-cn_16k-common` | 同上 |

说明：
- 首次真正执行任务（非 `AIVLOG_FAKE_MODELS=1`）时按需自动下载；模型在 worker 线程内懒加载，第一次任务会额外耗时。
- ClearerVoice 模型走 HuggingFace（`huggingface_hub.snapshot_download`，`repo_id=f"alibabasglab/{model_name}"`）。若无法直接访问 `huggingface.co`，可在启动前设置可信镜像，例如：`export HF_ENDPOINT=https://hf-mirror.com`（或 Windows PowerShell `$env:HF_ENDPOINT="https://hf-mirror.com"`），代码会把 checkpoint 落到 `data/models/clearvoice/checkpoints/<模型名>/`。
- FunASR 模型默认走 ModelScope（`AutoModel(..., hub="ms")`，`modelscope` 自动下载）；缓存由 `MODELSCOPE_CACHE` 控制，默认 `<model_cache_dir>/modelscope`（即 `data/models/modelscope`）。如需改用 HuggingFace 对应仓库，可在 `AutoModel` 传 `hub="hf"`（本项目默认 `ms`，不要求）。
- 手动预置模型的两种方式：
  1. 直接按上表把文件放到缓存目录（ClearerVoice 需要 `last_best_checkpoint` 及其中列出的 `.pt` 权重；FunASR 需要 `snapshots/master` 下的 `config.yaml`/`model.pt` 等文件）；
  2. 或预下载后通过环境变量指向：`MODELSCOPE_CACHE=/path/to/modelscope`、`HF_HOME=/path/to/huggingface`（`HF_HUB_CACHE` 同理）；`storage.model_cache_dir` 可改 ClearerVoice 根目录。
- 代理/网络：`HF_ENDPOINT=https://hf-mirror.com` 仅影响 HuggingFace；ModelScope 的连接需单独检查。首次下载总量约 4.4 GB（FRCRN 154 MB + SR 2.1 GB + paraformer 953 MB + punc 1.2 GB + cam++ 28 MB + vad 4 MB），请预留磁盘空间。

## 配置

主配置：[configs/default.yaml](../configs/default.yaml)（完整字段与含义见 [后端设计](design/02-backend-framework.md) §2）。常用项：

| 键 | 默认 | 说明 |
|---|---|---|
| `model_profile` | `default` | 选择 `profiles` 下的 profile；`lightweight` 为无增强/无超分/CPU 的示例 |
| `profiles.<name>.enhance.model` | `MossFormerGAN_SE_16K` | 新上传任务的默认 ClearerVoice 增强模型 |
| `profiles.<name>.sr.model` / `sr.enabled` | `MossFormer2_SR_48K` / `true` | 输出阶段逐片段升采样（仅说话人片段） |
| `profiles.<name>.asr.*` | `paraformer-zh` + `fsmn-vad` + `ct-punc` + `cam++` | FunASR 组件、`input_source: enhanced` 或 `original`、`low_confidence_threshold`；`spk_chunk_size: 2048`、`spk_cluster_samples: 10` 为长音频分块聚类参数 |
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
| `AIVLOG_CONFIG` | 配置文件路径（默认 [configs/default.yaml](../configs/default.yaml)） |
| `AIVLOG_DATA_DIR` | 数据根目录（覆盖 `storage.data_dir`；各子目录随之平移，模型缓存仍默认 `data/models`） |
| `AIVLOG_FAKE_MODELS=1` | 假模型模式（联调/测试，无需 GPU 与模型下载） |
| `AIVLOG_LOG_LEVEL` | 日志级别（默认 `INFO`，`DEBUG` 输出分块/阶段细节） |
| `HF_ENDPOINT` | HuggingFace 镜像（如 `https://hf-mirror.com`） |
| `MODELSCOPE_CACHE` / `HF_HOME` / `HF_HUB_CACHE` | 覆盖模型缓存目录（默认由 `storage.model_cache_dir` 推导） |
