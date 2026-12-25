# 安装与运行

[返回首页](../README.md)

[环境要求](#环境要求) · [安装](#安装) · [运行](#运行) · [环境排障](#环境排障) · [手动启动 vLLM](#手动启动-vllm)

## 环境要求

- Python 3.12（本项目使用 `.venv`）
- ffmpeg / ffprobe 在 PATH（`ffmpeg.bin` / `ffmpeg.ffprobe_bin` 可配置）
- Node.js 20.19+（20.x）或 22.12+（构建前端）
- NVIDIA GPU + CUDA（默认 `asr.device: cuda:0`；无 GPU 可用 `lightweight` profile 并把 device 改 `cpu`，或 `AIVLOG_FAKE_MODELS=1` 联调）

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

## 运行

Windows 完成安装后，双击项目根目录的 `start.bat`。脚本使用项目的 `.venv`，检查 FFmpeg 和 ffprobe，前端缺失或源文件较新时自动构建。服务就绪后自动打开本地网页，默认地址为 `http://127.0.0.1:28736/`。保留启动窗口，按 Ctrl+C 停止服务。MOSS 仍由任务按需启动。

若项目中已有 `data/processing-preview/workspaces` 且未设置 `AIVLOG_DATA_DIR` 或 `AIVLOG_CONFIG`，BAT 会使用该目录并打开 `http://127.0.0.1:28737/`。普通模式的任务仍保存在原目录。

重复启动会打开已运行的服务。新启动服务时，BAT 会自动重试上次退出时仍在运行或排队、启动检查后标记为中断的任务。先前已标记中断或失败的任务需在页面手动重试。设置环境变量 `AIVLOG_NO_BROWSER=1` 可关闭自动打开网页功能。

首次处理前请查看[模型下载与缓存](configuration.md#模型下载)。启动后可按[使用指南](usage.md)完成校验和导出。

## 环境排障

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

## 手动启动 vLLM

选择 MOSS 时，应用会按需启动服务。以下命令供单独验证服务时使用。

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
- 主流程接入：上传页选「MOSS」方案后由后端按需自动拉起/复用/停止该服务（`GET /api/moss/status`、`POST /api/moss/stop`；主任务补识别后或开始执行 VAD+ASR 任务时自动停止本工作区管理的服务），见 [MOSS 设计文档](design/06-moss-asr.md) §3；本节命令用于手动验证。
