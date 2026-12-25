<h1 align="center">AIVlogVoice</h1>

<p align="center"><strong>本地语音转文字、说话人分离与音频自动切分工具</strong></p>

<p align="center">Local speech-to-text (ASR), speaker diarization and audio segmentation for Chinese speech datasets.</p>

<p align="center">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-22a06b?style=flat-square" /></a>
  <img alt="Windows" src="https://img.shields.io/badge/Windows-0078D4?style=flat-square" />
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square" />
  <img alt="Vue 3" src="https://img.shields.io/badge/Vue-3-42B883?style=flat-square" />
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=flat-square" />
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/usage.md">使用指南</a> ·
  <a href="#导出示例">导出示例</a> ·
  <a href="docs/api.md">API</a> ·
  <a href="https://github.com/CharlinChen/AIVlogVoice/issues">反馈问题</a>
</p>

AIVlogVoice 可以把一整段 Vlog、播客或访谈录音按说话人切成短音频。比如你只需要访谈嘉宾的声音，可以筛出嘉宾的片段，听一遍、校对文字，再批量导出 MP3 和对应的转写文本。音频处理在本机完成，浏览器就是编辑界面。

![波形编辑器中显示相邻三段对话，可调整切分位置、说话人、转写文本和问题分类。画面使用模拟数据。](docs/assets/editor.png)

## 主要功能

- **长音频转写与视频转文字**　支持 WAV、MP3、M4A、FLAC 和 MP4 等格式。可选 FunASR（VAD + ASR）或 MOSS-Transcribe-Diarize，生成带时间戳的逐段文本。
- **说话人分离与声纹聚类**　标记每段对话的发言人，可用 CAM++ 对说话人重新聚类，试听后选择是否接受建议。多人同时说话时，重叠的人声仍在同一音轨中。
- **音频切片与波形编辑**　沿时间轴对比原音和处理后的音频，拖动分割线修正断句，双击拆分，按 Delete 合并相邻片段。
- **音频降噪与人声增强**　通过 ClearerVoice 进行语音增强（Speech Enhancement）和音频超分辨率（Audio Super-Resolution），支持响度归一化。只想改善音质时，可跳过 ASR 并保留校对后的文本。
- **语音数据标注与人工校验**　按说话人、时长和问题分类筛选，用数字键 `1`–`6` 标记通过、识别错误、音质差、截断、多说话人或不导出，自动播放下一段。

## 语音数据集制作

整理 **TTS 语音合成或声音克隆（Voice Cloning）素材**时，可以先按目标说话人和时长筛选，再排除噪声、截断和多人对话，得到单人音频与文本配对。项目负责素材预处理与校验，不训练模型或生成克隆语音。

制作 **ASR 语料**时，可以逐段修正识别结果，导出[音频和文本](#导出示例)。如果还需要静音区间、说话人标签和毫秒级起止时间，可另外导出完整时间轴 JSON。

## 快速开始

以下步骤适用于 Windows。推荐使用 Python 3.12、Node.js 20.19+（20.x）或 22.12+、FFmpeg 和 NVIDIA GPU。

```powershell
git clone https://github.com/CharlinChen/AIVlogVoice.git
cd AIVlogVoice
```

1. **安装依赖**。按[安装指南](docs/installation.md#安装)创建项目的 `.venv` 并安装前端依赖。使用 MOSS 时请先确认 [vLLM 与 CUDA 的版本要求](docs/installation.md#环境排障)。
2. **启动工作台**。双击项目根目录的 `start.bat`，或在 PowerShell 执行 `.\start.bat`。浏览器会自动打开[本地页面](http://127.0.0.1:28736/)。已有预览工作区时请查看[端口与任务目录说明](docs/installation.md#运行)。
3. **处理第一段录音**。选择识别方案，拖入音频文件。首次运行会按需下载模型。任务完成后点击「进入 → 导出校验 → 人工校验」，按 `1` 标记通过。

## 导出示例

在「导出校验」页筛选说话人，填写文件名前缀 `lin`，点击「导出通过音频」。下载的 ZIP 按原录音时间排序，包含逐段 MP3 和一份 `transcript.txt`。

```text
00:00:00 - 00:00:02	今天我们去哪里拍日出？	lin_001.mp3
00:00:06 - 00:00:08	好，趁天还没亮就出发。	lin_002.mp3
```

每行用 Tab 分隔时间范围、文本和文件名。导出时只打包[筛选范围内已通过的片段](docs/usage.md#人工校验与导出)。如需完整时间轴，在片段列表选择「更多操作 → 导出 JSON」。

## 文档与贡献

- [安装与排障](docs/installation.md) · [模型下载与配置](docs/configuration.md)
- [使用指南](docs/usage.md) · [片段编辑](docs/usage.md#片段编辑) · [校验快捷键](docs/usage.md#人工校验与导出)
- [开发与测试](docs/development.md) · [API 参考](docs/api.md) · [架构设计](docs/design/00-overview.md)

欢迎提交 [Issue](https://github.com/CharlinChen/AIVlogVoice/issues) 或 Pull Request。报告问题时请附上复现步骤、识别方案和脱敏后的错误日志。涉及录音时，请使用可公开分享的短样本。

## 致谢

感谢 [FunASR](https://github.com/modelscope/FunASR)、[MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)、[ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio)、[vLLM](https://github.com/vllm-project/vllm) 和 [FFmpeg](https://ffmpeg.org/)。

## 许可证

AIVlogVoice 采用 [MIT 许可证](LICENSE)。第三方依赖和模型权重遵循各自的许可条款。
