<h1 align="center">AIVlogVoice</h1>

<p align="center"><strong>把 Vlog、访谈和播客里的多人对话，整理成按说话人分类、带校对文本的音频片段。</strong></p>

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

![片段编辑器中的三段对话，橙色波形对应正在校对的第二段。画面使用模拟数据。](docs/assets/editor.png)

## 主要功能

AIVlogVoice 在本机处理录音，在浏览器里提供一条连续的时间轴。比如一段双人访谈，你可以只听其中一位说话人的片段，遇到断句不准时再切回前后文，修好分割线后继续校验。

- **转写与说话人分离**　选择 FunASR 或 MOSS，自动生成带时间戳、说话人和文本的片段。
- **波形编辑**　对比原音和处理后的音频，拖动分割线调整边界，双击波形拆分，选中分割线按 Delete 合并，逐行校对文本。
- **音频增强**　按需降噪、增强人声、提高采样率或统一响度。已有校对文本时，可跳过 ASR。
- **连续校验**　按说话人、时长和问题分类筛选，用数字键 `1`–`6` 标记当前片段，自动播放下一段。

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
