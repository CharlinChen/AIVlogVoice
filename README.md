# AIVlogVoice

本地运行的 Vlog 音频处理工具。上传录音后，可用 FunASR 或 MOSS 转写、区分说话人，并输出连续时间轴和逐段 MP3。录音详情页支持试听、编辑、重聚类、优化分段和导出 JSON。

[使用流程](#使用流程) · [环境要求](#环境要求) · [安装](#安装) · [运行](#运行) · [测试](#测试) · [API 概览](#api-概览)

## 使用流程

完成[安装](#安装)后，在 Windows 双击 `start.bat`，默认打开 [本地页面](http://127.0.0.1:28736/)。上传录音时可选择识别方案，并分别配置识别前和生成音频时的处理选项。任务完成后，点击「进入」打开录音详情页。

| 操作 | 用法 |
|---|---|
| 试听与筛选 | 播放片段，按说话人或低置信度筛选，也可以点击说话人标签筛选。 |
| 编辑片段 | 点击「编辑」修改说话人或文本，比较原音和当前输出。调整起止时间后，可从原始录音重新处理该片段。 |
| 说话人重聚类 | 从每段当前保存的输出 MP3 提取 CAM++ 声纹，再进行凝聚层次聚类。弹窗显示进度和建议，试听的也是输出音频。勾选后点击「接受所选」，或点击「全部接受」。 |
| 分段优化 | 设置短空白阈值以及前处理、ASR、后处理参数，然后点击「开始优化」。边界变化的片段从原始录音重新处理，全部成功后一次性保存。 |
| 导出 JSON | 下载完整时间轴、说话人标签、文本和片段文件名。MP3 可在工作区的 `output/` 中找到。 |

### 分段优化规则

- 相邻两段属于同一说话人时合并。
- 两段语音之间的空白短于阈值，且前后是同一说话人时，合并这三段。
- 两段语音之间的空白短于阈值，且前后是不同说话人时，将空白平分给前后两段。长度为奇数毫秒时，余下的 1 ms 分给后段。

短空白阈值默认为 500 ms，可设为 0–2000 ms 的整数。空白时长等于阈值时保留。设为 0 可关闭空白处理。

## 功能

- **上传即处理**：任意 ffmpeg 可读音频（wav/mp3/m4a/aac/flac/ogg 等），每条音频生成独立工作区 `data/workspaces/<task_id>/`
- **音频管线**：中间 WAV 使用 32 位浮点，片段仍输出为 MP3。相同采样率和声道数下，浮点 WAV 的音频数据约占 16 位 PCM 的两倍空间。
  - `preprocess`：ffprobe 读取时长/采样率/声道，生成 16 kHz 单声道 WAV（原始文件只读）
  - `enhance`：ClearerVoice 降噪/人声增强，上传页可选模型，默认 `MossFormerGAN_SE_16K`（分块 + 交叉淡入淡出）
  - `asr`：FunASR `paraformer-zh` + `fsmn-vad` + `ct-punc` + `cam++` 聚类，句子级时间轴；长音频采用分块谱聚类 + 抽样二次聚类（修复 FunASR 在大 embedding 数下的 UMAP 聚类塌缩）
  - `contiguity`：句内大静音拆分、连续时间轴补齐（`low_confidence` / `non_speech` 填充段）、共享边界能量谷底吸附
  - `split`：从 16 kHz 增强音频切出片段；**仅说话人片段**逐片段 `MossFormer2_SR_48K` 升采样 16k→48k，非说话人片段保持 16k；逐片段响度归一（目标 -16 LUFS + 限幅）；MP3 编码（`libmp3lame -q:a 4`，DVD 质量）落盘到 `output/speakers/<speaker_id>/` 或 `output/non_speech/`
  - `finalize`：写 `result.json`（单一事实来源，schema_version=1）
- **前端**（Vue 3 + Vite + TypeScript，三条路由）
  - `/` 上传 / 任务列表（进度条、重试、删除）
  - `/tasks/:taskId` 录音详情页，包含片段列表、说话人重聚类、分段优化和 JSON 导出
  - `/tasks/:taskId/segments/:segmentId` 片段编辑页，支持原音与输出对比试听、编辑文本和说话人、调整时间并从原音重新处理
- **导出 JSON**：按时间顺序包含全部片段（`segment_id`、`start_ms`/`end_ms`、`speaker_id`、`speaker_display_name`、`text`、`kind`、`audio_file`），不打包音频
- **可配置**：模型 profile、阈值、编码参数、边界精修参数均在 `configs/default.yaml`

## 技术栈

Python 3.12、FastAPI、uvicorn、Pydantic v2、PyYAML、ffmpeg/ffprobe、ClearerVoice、FunASR、PyTorch（CUDA 13.2）、vLLM 0.35.0（Windows 社区 wheel；任务选项 `asr_engine=moss` 时按需启动，补识别后释放显存，见「启动 vLLM」与 06 设计文档）；前端 Vue 3 + Vite + TypeScript。

## 目录结构

```text
AIVlogVoice/
├── backend/
│   ├── main.py                 FastAPI 入口（lifespan 启动 worker、路由、静态托管 frontend/dist）
│   ├── config.py               配置加载（YAML + 环境变量）与模型缓存路径
│   ├── api/                    任务、片段、说话人、时间轴和操作状态接口
│   ├── services/               workspace.py / task_queue.py / progress.py / export.py / cleanup.py / speakers.py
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

## 环境要求

- Python 3.12（本项目使用 `.venv`）
- ffmpeg / ffprobe 在 PATH（`ffmpeg.bin` / `ffmpeg.ffprobe_bin` 可配置）
- Node.js 20.19+（20.x）或 22.12+（构建前端）
- NVIDIA GPU + CUDA（默认 `asr.device: cuda:0`；无 GPU 可用 `lightweight` profile 并把 device 改 `cpu`，或 `AIVLOG_FAKE_MODELS=1` 联调）

### 模型下载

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
- ClearerVoice 模型走 HuggingFace（`huggingface_hub.snapshot_download`，`repo_id=f"alibabasglab/{model_name}"`）。若本机 `huggingface.co` 不可直连，启动前设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`（或 Windows PowerShell `$env:HF_ENDPOINT="https://hf-mirror.com"`），代码会把 checkpoint 落到 `data/models/clearvoice/checkpoints/<模型名>/`。
- FunASR 模型默认走 ModelScope（`AutoModel(..., hub="ms")`，`modelscope` 自动下载）；缓存由 `MODELSCOPE_CACHE` 控制，默认 `<model_cache_dir>/modelscope`（即 `data/models/modelscope`）。如需改用 HuggingFace 对应仓库，可在 `AutoModel` 传 `hub="hf"`（本项目默认 `ms`，不要求）。
- 手动预置模型的两种方式：
  1. 直接按上表把文件放到缓存目录（ClearerVoice 需要 `last_best_checkpoint` 及其中列出的 `.pt` 权重；FunASR 需要 `snapshots/master` 下的 `config.yaml`/`model.pt` 等文件）；
  2. 或预下载后通过环境变量指向：`MODELSCOPE_CACHE=/path/to/modelscope`、`HF_HOME=/path/to/huggingface`（`HF_HUB_CACHE` 同理）；`storage.model_cache_dir` 可改 ClearerVoice 根目录。
- 代理/网络：`HF_ENDPOINT=https://hf-mirror.com` 仅影响 HuggingFace；ModelScope 直连即可。首次下载总量约 4.4 GB（FRCRN 154 MB + SR 2.1 GB + paraformer 953 MB + punc 1.2 GB + cam++ 28 MB + vad 4 MB），请预留磁盘空间。

## 安装

依赖用 `uv` 管理。**唯一环境**：ClearerVoice/FunASR 传统管线与 vLLM（MOSS-Transcribe-Diarize 加速）共用同一个 `.venv`，`pyproject.toml` 已按合并后的版本锁定依赖。

版本背景：vLLM 的 Windows 社区 wheel（`vllm 0.35.0`，见下）硬性要求 `torch==2.14.1+cu132`、`torchaudio==2.11.1+cu132`、`torchvision 0.29.2+cu132`、`transformers>=5.16.1,<5.26.0`；而传统管线要求 `numpy<2`（ClearerVoice）。因此整套依赖固定在 cu132 + transformers 5.25.1 + numpy 1.26.4。

```bash
# 0) 创建工作区虚拟环境（Python 3.12）
uv venv --python 3.12 .venv

# 1) 下载 vllm-windows 社区 wheel（vLLM 0.35.0，cp312 / CUDA 13.2）
mkdir -p wheels
curl -fL "https://github.com/SystemPanic/vllm-windows/releases/download/v0.35.0/vllm-0.35.0-cp312-cp312-win_amd64.whl" \
  -o wheels/vllm-0.35.0-cp312-cp312-win_amd64.whl

# 2) 约束 + 覆盖（见下方「为什么需要这两份文件」）
printf 'numpy==1.26.4\n' > constraints.txt
printf 'opencv-python-headless==4.10.0.84\nfastapi==0.168.3\n' > overrides.txt

# 3) 一次性安装：vLLM（含 audio extra）+ 项目依赖（torch/transformers 会被解析为 cu132 版本）
uv pip install --python .venv/Scripts/python.exe \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu132 \
  -c constraints.txt --overrides overrides.txt \
  "wheels/vllm-0.35.0-cp312-cp312-win_amd64.whl[audio]" -e .

# 4) 前端依赖
cd frontend && npm ci
```

> 只做传统管线（不装 vLLM）时也可按上面步骤只执行 `-e .` 与第 4 步的等价命令；`-e .` 会把 `torch==2.14.1`/`torchaudio==2.11.1` 解析为 PyPI 上的 CPU 版，因此**必须**带 `--extra-index-url https://download.pytorch.org/whl/cu132`（或先按等价方式从 cu132 源装 GPU 版 torch/torchaudio/torchvision，再 `-e .`）。

为什么需要这两份文件：
- `constraints.txt`：ClearerVoice 要求 `numpy<2`，必须锁 `numpy==1.26.4`。
- `overrides.txt`（两条都是为兼容传统管线而故意偏离 vLLM 元数据的声明，经实测可用）：
  - `opencv-python-headless==4.10.0.84`：vLLM 声明要求 `>=4.13.0`，但该版本起要求 `numpy>=2`，与 `numpy==1.26.4` 冲突；4.10.0.84 与已装的 `opencv-python==4.10.0.84` 同版，满足 numpy<2。
  - `fastapi==0.168.3`：vLLM 声明要求 `fastapi[standard]<0.137.0`，项目本身需要 `fastapi==0.168.3`（Starlette 1.x）。实测 vLLM 的转写 API 在本项目 FastAPI 版本下正常提供服务；`uv pip check` 会报这两条不一致，属预期。

### 环境坑（复刻时必看）

1. **vLLM 官方不支持原生 Windows**，必须用社区移植版 `SystemPanic/vllm-windows` 的 v0.35.0 wheel；该 wheel 只提供 `cp312` + CUDA 13.2 + `torch 2.14.1+cu132`（RTX 30/40/50 系可用）。本机驱动要求 CUDA UMD ≥ 13.2（本机 617.71 / 13.4）。
2. **`vllm serve` 在 Windows 控制台会因 GBK 编码崩溃**（打印 banner 时 `UnicodeEncodeError`）。启动前设置 `PYTHONUTF8=1 PYTHONIOENCODING=utf-8`。
3. **8GB 显存启动 vLLM 加载 MOSS 必须限制 profiling 用的虚拟音频长度**：vLLM 内置的 MOSS 实现在显存 profiling 时生成 90 分钟虚拟音频（`MAX_AUDIO_DURATION_S = 90*60`），8GB 卡上会得到负的 KV cache 预算（`No available memory for the cache blocks`）。用 `--limit-mm-per-prompt '{"audio":{"count":1,"length":160000}}'`（160000 samples = 10 秒 @16k，实测 8GB 显存可启动，KV cache 约 4.4 GiB；更大的值按显存调）绕过，无需改 `site-packages`。
4. **Windows 要求 `VLLM_CUDART_SO_PATH`**：指向 `<venv>/Lib/site-packages/nvidia/cu13/bin/x86_64/cudart64_13.dll`（或 `torch/lib/cudart64_13.dll`）。
5. **`--limit-mm-per-prompt` 的 `length` 只影响 profiling 用的虚拟音频尺寸**；实际请求音频长度仍受模型 90 分钟上限约束（超长请按 5~10 分钟分块后自行合并）。
6. **uv 解析时第 1 次 `--index-strategy unsafe-best-match`**：因为 `torch==2.14.1+cu132` / `xformers==0.0.35` 等只存在于 PyTorch cu132 源或与 PyPI 存在版本交错，必须加 `--index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu132`。
7. **`vllm[audio]` 的 extra 必须带上**：缺 `av`/`soundfile`/`scipy`/`soxr` 时服务能起，但请求会被拒（`Invalid or unsupported audio file`）。
8. **vLLM 会拖带 `transformers<5.26`**：原项目传递解析到的是 `transformers 5.27.1`，合并后被钉到 `5.25.1`；FunASR 原生态模型与 ClearerVoice 实测正常。若后续引入依赖 `transformers>=5.26` 的新模型，会与该上限冲突。
9. **`flashinfer-python` 等 Windows 依赖来自 GitHub release 直链**（`SystemPanic/flashinfer-windows`、`SystemPanic/quack-windows`）；GitHub 不可达时安装会失败，需要代理。
10. **ClearerVoice 下载路径受当前目录影响**：ClearerVoice 以**进程当前工作目录**下的 `checkpoints/<模型名>` 为默认 `checkpoint_dir`。本项目 `models.py` 在加载前 `os.chdir(<model_cache_dir>/clearvoice)` 规避了这一点；自己写脚本加载 ClearerVoice 时务必同样设置（或在 `data/models/clearvoice/` 下运行），否则会在项目根目录重新下载一份约 2.2GB 的 `checkpoints/`。
11. **`HF_ENDPOINT=https://hf-mirror.com` 仅影响 HuggingFace**：ClearerVoice 与 vLLM 拉模型都走 HF；ModelScope（FunASR）直连。本机 `huggingface.co` 直连不可达时必须设这个镜像，否则 ClearerVoice 首次下载失败。
12. **`pyproject.toml` 显式声明包发现范围**：`[tool.setuptools.packages.find] include = ["backend*"]`，避免 setuptools 自动发现把 `data/`、`frontend/`、`参考仓库代码/` 等顶层目录当包导致 `-e .` 失败；`[build-system]` 使用 `setuptools>=77`。

### 启动 vLLM（MOSS-Transcribe-Diarize）服务

模型：`OpenMOSS-Team/MOSS-Transcribe-Diarize`（HuggingFace，约 1.8 GB），本地目录 `data/models/moss-transcribe-diarize/`（下载方式：`HF_ENDPOINT=https://hf-mirror.com .venv/Scripts/hf.exe download OpenMOSS-Team/MOSS-Transcribe-Diarize --local-dir data/models/moss-transcribe-diarize`）。

```bash
# Git Bash（Windows）
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 \
VLLM_CUDART_SO_PATH="$(pwd)/.venv/Lib/site-packages/nvidia/cu13/bin/x86_64/cudart64_13.dll" \
.venv/Scripts/vllm.exe serve data/models/moss-transcribe-diarize \
  --served-model-name moss-transcribe-diarize --trust-remote-code \
  --host 127.0.0.1 --port 8898 \
  --max-model-len 16384 --gpu-memory-utilization 0.8 --max-num-seqs 1 \
  --limit-mm-per-prompt '{"audio":{"count":1,"length":160000}}'

# PowerShell
$env:PYTHONUTF8="1"; $env:PYTHONIOENCODING="utf-8"
$env:VLLM_CUDART_SO_PATH="$PWD\.venv\Lib\site-packages\nvidia\cu13\bin\x86_64\cudart64_13.dll"
.venv\Scripts\vllm.exe serve data/models/moss-transcribe-diarize --served-model-name moss-transcribe-diarize `
  --trust-remote-code --host 127.0.0.1 --port 8898 --max-model-len 16384 --gpu-memory-utilization 0.8 --max-num-seqs 1 `
  --limit-mm-per-prompt '{"audio":{"count":1,"length":160000}}'
```

调用（OpenAI 兼容转写接口，`response_format=diarized_json` 返回带时间戳/说话人标签的结构化 `segments`）：

```bash
curl -s -X POST http://127.0.0.1:8898/v1/audio/transcriptions \
  -F file=@your_clip.wav -F model=moss-transcribe-diarize \
  -F response_format=diarized_json -F temperature=0 -F max_completion_tokens=8192
```

- 实测（RTX 4060 Laptop 8GB，5 分钟 16k 单声道片段）：vLLM ~8~10s/块（生成吞吐 ~100 tok/s），同环境 Transformers 原生 ~62s/块（~16 tok/s），约 7 倍。
- 显存占用：模型权重 1.7 GiB + KV cache 4.4 GiB 左右；`--gpu-memory-utilization` 可按显存调。
- 关闭服务：停止 `vllm serve` 进程即可（Windows 上 `Ctrl+C` 后确认后台 python 子进程已退出）。
- 主流程接入：上传页选「MOSS」方案后由后端按需自动拉起/复用/停止该服务（`GET /api/moss/status`、`POST /api/moss/stop`；主任务补识别后或开始执行 VAD+ASR 任务时自动停止本工作区管理的服务），见 `docs/design/06-moss-asr.md` §3；本节命令用于手动验证。

## 配置

主配置：`configs/default.yaml`（完整字段与含义见 `docs/design/02-backend-framework.md` §2）。常用项：

| 键 | 默认 | 说明 |
|---|---|---|
| `model_profile` | `default` | 选择 `profiles` 下的 profile；`lightweight` 为无增强/无超分/CPU 的示例 |
| `profiles.<name>.enhance.model` | `MossFormerGAN_SE_16K` | 新上传任务的默认 ClearerVoice 增强模型 |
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

Windows 完成安装后，双击项目根目录的 `start.bat`。脚本使用项目的 `.venv`，检查 FFmpeg 和 ffprobe，前端缺失或源文件较新时自动构建。服务就绪后自动打开本地网页，默认地址为 `http://127.0.0.1:28736/`。保留启动窗口，按 Ctrl+C 停止服务。MOSS 仍由任务按需启动。

若项目中已有 `data/processing-preview/workspaces` 且未设置 `AIVLOG_DATA_DIR` 或 `AIVLOG_CONFIG`，BAT 会使用该目录并打开 `http://127.0.0.1:28737/`。普通模式的任务仍保存在原目录。

重复启动会打开已运行的服务。新启动服务时，BAT 会自动重试上次退出时仍在运行或排队、启动检查后标记为中断的任务。先前已标记中断或失败的任务需在页面手动重试。设置环境变量 `AIVLOG_NO_BROWSER=1` 可关闭自动打开网页功能。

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

测试使用假模型，无需 GPU 或模型下载，覆盖上传、时间轴连续性、试听、编辑、导出和失败回滚。[时间轴测试](tests/test_timeline.py)还覆盖输出 MP3 重聚类、选择性接受、可调空白阈值以及长片段 MOSS 分块。前端类型和生产构建可用 `npm --prefix frontend run build` 检查。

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
| GET | `/api/tasks/{id}/segments/{seg}/original-audio` | 试听原始录音的片段区间 |
| POST | `/api/tasks/{id}/timeline/speaker_recluster` | 对当前片段输出音频重聚类 → 202 `{op_id}` |
| POST | `/api/tasks/{id}/timeline/speaker_recluster/{op_id}/apply` | 用 `segment_ids` 接受所选建议，或用 `accept_all: true` 接受全部 |
| POST | `/api/tasks/{id}/timeline/segment_optimize` | 提交 `short_gap_ms` 和重处理 `options` → 202 `{op_id}` |
| GET | `/api/operations/{op_id}` | 查询单片段重处理、重聚类或分段优化的状态和结果 |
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
- 后处理使用 CPU 线程池和 GPU 动态分批。FRCRN 降噪最多 8 段，MossFormer2 超分最多 4 段，超分只合并梅尔帧数一致的片段。批量失败时自动减半重试。逐段断点保存在任务的 `work/split_checkpoints` 中，重试时会检查已有 MP3 并恢复响度统计。旧版没有断点的输出无法直接复用。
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
- `docs/design/06-moss-asr.md`：MOSS 识别与 vLLM 服务
