# Vlog 音频处理工具方案

> 方案范围：降噪 / 人声增强、匿名说话人分离、中文 ASR、句子级时间轴。  
> 技术选型：ClearerVoice-Studio + FunASR。  
> 方案状态：验证阶段；暂不考虑商业授权约束，不做逐字强制对齐，也不识别说话人的真实身份。

## 1. 结论

验证阶段建议只引入两套开源项目：

- **ClearerVoice-Studio**：负责语音增强、降噪；需要时可增加语音分离模型。
- **FunASR**：负责 VAD、中文 ASR、标点恢复、匿名说话人聚类和句子级时间戳。

这套组合足以搭建第一版可用原型。当前不需要额外引入 WhisperX、pyannote、WeSpeaker 或独立 Forced Aligner。

需要明确一个边界：FunASR 的 `sentence_info` 可以提供句子/语音片段的起止时间及匿名说话人编号，但分段质量依赖 ASR 时间戳、标点和 VAD 结果，不等同于人工校准的精确字幕时间轴。对于本项目所需的句子级时间轴，建议先使用它，后续通过真实 Vlog 样本验证精度。

## 2. 需求范围与非目标

### 2.1 本期需要实现

| 能力 | 说明 | 实现组件 |
|---|---|---|
| 降噪 | 降低环境噪声，改善人声可懂度 | ClearerVoice-Studio |
| 人声增强 | 在噪声环境下增强语音 | ClearerVoice-Studio |
| 说话人分离 | 将同一条录音中的不同说话人标为 Speaker 0、Speaker 1 等 | FunASR + CAM++ 聚类 |
| ASR | 中文语音转文字，恢复标点 | FunASR Paraformer + CT-Punc |
| 句子级时间轴 | 为每个句子生成开始、结束时间 | FunASR VAD / timestamp / punctuation pipeline |

### 2.2 本期不需要实现

- 不识别说话人的真实姓名或现实身份。
- 不要求跨视频识别同一个人。`Speaker 0` 只在当前音频任务中有效。
- 不要求逐字或逐词时间戳，因此暂时不接 Forced Aligner。
- 不把背景音乐分离作为默认必经步骤。若测试样本确实存在强背景音乐，再启用 ClearerVoice 的语音分离模型做专项验证。
- 不做实时流式处理，先以离线文件处理为主。

## 3. 技术选型

### 3.1 ClearerVoice-Studio：音频增强

项目地址：<https://github.com/modelscope/ClearerVoice-Studio>  
Python 使用说明：<https://github.com/modelscope/ClearerVoice-Studio/tree/main/clearvoice>

ClearerVoice 提供统一的推理接口，覆盖 Speech Enhancement、Speech Separation、Speech Super-Resolution 和 Audio-Visual Target Speaker Extraction 等任务。

本期重点测试以下模型：

| 模型 | 采样率 | 用途 | 建议 |
|---|---:|---|---|
| `FRCRN_SE_16K` | 16 kHz | 语音增强、降噪 | 优先作为 ASR 前处理候选，采样率与常见 ASR 输入一致 |
| `MossFormer2_SE_48K` | 48 kHz | 全频带语音增强 | 作为高采样率音质增强候选 |
| `MossFormerGAN_SE_16K` | 16 kHz | 语音增强 | 与 FRCRN 做横向效果对比 |
| `MossFormer2_SS_16K` | 16 kHz | 语音分离 | 可选；仅在背景声/多人重叠导致增强不足时测试 |

**第一轮不要把多个增强模型串联使用。** 每个模型单独处理同一批样本，比较降噪效果、语音失真和 ASR 识别变化后再选型。

安装与调用示例：

```bash
pip install clearvoice
```

```python
from clearvoice import ClearVoice

# 先测试 16 kHz FRCRN，方便直接接入 ASR 分支
enhancer = ClearVoice(
    task="speech_enhancement",
    model_names=["FRCRN_SE_16K"],
)

output = enhancer(
    input_path="audio_original_16k.wav",
    online_write=False,
)

enhancer.write(
    output,
    output_path="audio_enhanced_16k.wav",
)
```

若要测试 48 kHz 模型，将模型名替换为 `MossFormer2_SE_48K`，并将输入准备为 48 kHz WAV：

```python
enhancer = ClearVoice(
    task="speech_enhancement",
    model_names=["MossFormer2_SE_48K"],
)
```

ClearerVoice 官方 README 说明：可通过 `pip install clearvoice` 安装；单文件 WAV 推理可以返回结果后再调用 `write()` 落盘。非 WAV 格式处理依赖 FFmpeg。

### 3.2 FunASR：ASR、说话人分离与句子时间轴

项目地址：<https://github.com/modelscope/FunASR>  
中文 Python API：<https://github.com/modelscope/FunASR/blob/main/docs/python_api_zh.md>

建议第一版采用以下组件组合：

| 组件 | 建议模型 | 作用 |
|---|---|---|
| ASR | `paraformer-zh` | 中文语音识别 |
| VAD | `fsmn-vad` | 检测语音区域，支持长音频切分 |
| 标点恢复 | `ct-punc` | 为转写文本补充标点，辅助形成句子边界 |
| 说话人特征 | `cam++` | 提取语音片段的说话人 embedding |
| 说话人聚类 | FunASR 内置 ClusterBackend | 自动聚类并分配匿名 Speaker ID |

FunASR 的 `AutoModel` 可以将这些组件组合在同一条推理流水线中。配置 `vad_model`、`punc_model` 和 `spk_model` 后，模型会基于 VAD 片段进行识别、恢复时间偏移，并为句子/片段分配说话人编号。

示例：

```bash
pip install funasr modelscope
```

```python
from funasr import AutoModel

model = AutoModel(
    model="paraformer-zh",
    vad_model="fsmn-vad",
    punc_model="ct-punc",
    spk_model="cam++",
    spk_mode="punc_segment",
    max_num_spks=8,
    device="cuda",
)

results = model.generate(
    input="audio_enhanced_16k.wav",
    batch_size_s=300,
    sentence_timestamp=True,
    return_spk_res=True,
)

for item in results:
    for seg in item.get("sentence_info", []):
        start_ms = seg.get("start")
        end_ms = seg.get("end")
        speaker_id = seg.get("spk")
        text = seg.get("text") or seg.get("sentence") or ""

        print(start_ms, end_ms, speaker_id, text)
```

说明：

- `start`、`end` 的单位是毫秒。
- `spk` 是当前录音内的匿名说话人编号，不是现实身份。
- `max_num_spks` 是自动估计说话人数的上限，不是指定说话人数。
- 如果已知录音中确切有几个人，可以在 `generate()` 时通过 `preset_spk_num` 提供人数提示。例如：`preset_spk_num=2`。
- `spk_mode="punc_segment"` 优先按标点句切分并分配说话人；如果模型结果缺少可用标点或时间戳，FunASR 可能回退到 `vad_segment`，此时分段更接近 VAD 语音区间，不一定是完整语法句子。
- 配置 `spk_model` 时必须同时配置 `vad_model`。只配置 CAM++ 而不配置 VAD，不会启用这条说话人分离流水线。

## 4. 总体处理流程

```text
输入视频 / 音频
       |
       v
FFmpeg 提取音频、读取时长和音轨信息
       |
       +------------------------------+
       |                              |
       v                              v
保留原始音频                     生成模型输入音频
       |                         （单声道 / 目标采样率）
       |                              |
       |                              v
       |                       ClearerVoice 增强
       |                              |
       |                              v
       |                       增强音频 WAV
       |                              |
       |                              v
       |                       FunASR Pipeline
       |                  VAD + Paraformer + CT-Punc
       |                             + CAM++ 聚类
       |                              |
       +------------------------------+
                      |
                      v
             统一时间轴与结果归一化
                      |
                      v
       JSON / SRT / 字幕编辑器 / 时间轴 UI
```

### 4.1 音频预处理

建议保留原始音轨，并额外生成模型需要的 WAV 文件。不要直接覆盖原始音频。

例如，生成供 16 kHz 模型使用的单声道 PCM WAV：

```bash
ffmpeg -i input.mp4 -map 0:a:0 -vn -ac 1 -ar 16000 -c:a pcm_s16le audio_original_16k.wav
```

如需测试 `MossFormer2_SE_48K`，另生成 48 kHz 音频：

```bash
ffmpeg -i input.mp4 -map 0:a:0 -vn -ac 1 -ar 48000 -c:a pcm_s16le audio_original_48k.wav
```

如果增强结果是 48 kHz，而 FunASR 使用的模型需要 16 kHz，再重采样生成 ASR 输入：

```bash
ffmpeg -i audio_enhanced_48k.wav -ac 1 -ar 16000 -c:a pcm_s16le audio_enhanced_16k.wav
```

注意：

- 原始视频和音频文件始终保留，增强文件只作为派生结果。
- 如果 Vlog 是多声道录音，先保留原始多声道文件，再生成模型输入的单声道版本；不要丢弃原始声道信息。
- 记录音频流的 `start_time`、时长和采样率。如果预处理过程中裁剪了开头或结尾，必须把裁剪偏移量记录下来，最终时间戳需要映射回视频原始时间轴。
- 单纯重采样不改变时间位置；但裁剪、拼接、分块后必须处理偏移量。

### 4.2 增强音频与原始音频如何选择

降噪并不保证 ASR 或说话人聚类一定变好。过强的增强可能损伤辅音、气声、尾音等细节，也可能改变说话人特征。

验证阶段建议同一批音频至少跑三组：

1. 原始音频 → FunASR。
2. FRCRN 增强音频 → FunASR。
3. MossFormer2 增强音频 → FunASR（如果需要验证 48 kHz 路线）。

分别比较 ASR 正确率、说话人分离结果和听感，再决定默认使用哪条输入分支。第一版可以先将增强音频用于 ASR，同时保留原始音频作为对照；不要假设增强后所有指标都会提升。

## 5. 统一结果数据结构

业务层不要直接依赖 FunASR 的原始返回对象。建议将其归一化成自己的统一 Schema。

示例：

```json
{
  "audio_duration_ms": 120000,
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
      "text": "今天我们来测试这款设备。"
    },
    {
      "segment_id": "seg_0002",
      "start_ms": 3600,
      "end_ms": 5200,
      "speaker_id": "speaker_1",
      "text": "看起来效果不错。"
    }
  ]
}
```

字段约定：

| 字段 | 类型 | 说明 |
|---|---|---|
| `audio_duration_ms` | integer | 原始视频音轨时长，毫秒 |
| `speaker_id` | string / null | 当前音频任务内的匿名说话人编号；无法判断时允许为空 |
| `start_ms` | integer | 片段相对原始音频时间轴的开始时间 |
| `end_ms` | integer | 片段相对原始音频时间轴的结束时间 |
| `text` | string | 句子文本，包含恢复后的标点 |

归一化时需要处理以下情况：

- FunASR 的 `sentence_info` 在不同模型路径下可能出现 `text` 或 `sentence` 字段，适配层应兼容两者。
- FunASR 时间单位是毫秒，业务层统一使用毫秒，避免秒与毫秒混用。
- 过滤或标记 `end_ms <= start_ms`、越界时间戳和空文本片段。
- `speaker_id` 只在一次音频任务内有效，不要将 `speaker_0` 当成用户全局身份。
- 相邻同一说话人的句子可以在 UI 层连续展示，但不要在数据层随意合并，以免破坏原始句子边界。

## 6. 关键限制与风险

### 6.1 说话人分离不是完美的

CAM++ + 聚类适合把录音里的语音片段分成若干匿名说话人，但以下情况容易出错：

- 说话人发言时间很短，无法提取足够稳定的声音特征。
- 两个人音色相近，或同一个人的音色随情绪、距离、音量明显变化。
- 背景音乐、环境噪声或混响较重。
- 多人同时讲话，语音发生重叠。
- 一句话内部发生说话人切换，但标点分句没有把它切开。

对于重叠讲话，当前输出通常会给一个片段分配一个主要说话人标签，不代表已经完成多声道的重叠语音拆分。若后续确实需要把同时讲话的两个人声拆成独立音轨，再单独评估语音分离模型。

### 6.2 句子级时间戳的含义

本方案不做逐字对齐。句子开始和结束时间是模型流水线给出的片段级边界，适合字幕段落和时间轴展示，但不应宣传为逐字精准卡点。

`punc_segment` 依赖可用的标点和时间戳。如果回退为 `vad_segment`，返回边界可能是连续语音区域，而非严格的标点句。验证时应检查实际 `sentence_info`，并用视频播放人工抽查边界。

### 6.3 时间轴必须以原始媒体为基准

- 所有模型结果最终都要映射回原始音频/视频时间轴。
- 不同模型的采样率不同，不代表时间轴不同。
- 分段推理时，合并结果要加回每个分块在原始音频中的起始偏移。
- 如果增强模型输出长度与输入长度不一致，应先查明原因并做时间映射验证，不能直接假定时间戳天然一致。

## 7. 验证计划

建议先准备 30～50 段真实 Vlog 片段，每段 30 秒至数分钟，覆盖以下场景：

| 场景 | 重点验证 |
|---|---|
| 安静室内，单人说话 | ASR 基线、句子边界 |
| 室外环境噪声 | 降噪效果、ASR 是否改善 |
| 风噪 / 交通噪声 | 增强是否产生语音失真 |
| 背景音乐 | 语音可懂度、说话人聚类稳定性 |
| 两人轮流对话 | Speaker 分配准确率 |
| 三人及以上对话 | 自动估计说话人数是否合理 |
| 短句、频繁打断 | 短语音导致的聚类错误 |
| 多人同时说话 | 重叠语音情况下的能力边界 |

建议记录以下指标：

- **ASR**：人工校对文本后计算 CER（中文字符错误率）。
- **说话人分离**：抽样人工标注真实说话人，统计错分、漏分、合并和拆分情况；有条件时计算 DER。
- **时间轴**：抽查句子起止时间与实际语音起止的偏差，统计平均偏差和 P95 偏差。
- **增强效果**：同一片段进行增强前后盲听，重点听辅音、尾音、齿音和人声自然度；同时观察增强前后的 CER 变化。
- **性能**：记录音频时长、模型处理耗时、显存峰值和 CPU 内存占用。

## 8. 第一阶段实施顺序

1. **先打通 FunASR**：使用原始 16 kHz WAV，输出 `sentence_info`，确认文本、起止时间和 `spk` 字段均可用。
2. **再接 ClearerVoice**：优先测试 `FRCRN_SE_16K`，生成增强音频并重复跑 FunASR。
3. **做原始/增强对照**：对比 CER、Speaker 分配和主观听感，不预设增强结果一定更好。
4. **补充 48 kHz 路线**：如有高质量音频输出需求，再测试 `MossFormer2_SE_48K`。
5. **统一 JSON 输出**：将 FunASR 返回值转换成业务 Schema，为字幕编辑、音频播放和后续时间轴 UI 提供稳定接口。
6. **按真实问题决定是否增加模块**：只有在背景音乐分离、重叠说话人拆分或句子边界精度不满足需求时，再评估额外模型。

## 9. 参考项目与文档

- ClearerVoice-Studio：<https://github.com/modelscope/ClearerVoice-Studio>
- ClearerVoice Python 使用说明：<https://github.com/modelscope/ClearerVoice-Studio/tree/main/clearvoice>
- FunASR：<https://github.com/modelscope/FunASR>
- FunASR 中文 Python API：<https://github.com/modelscope/FunASR/blob/main/docs/python_api_zh.md>
- FunASR 中文教程：<https://github.com/modelscope/FunASR/blob/main/docs/tutorial/README_zh.md>

---

**最终建议：** 第一版只部署 ClearerVoice-Studio 和 FunASR。ClearerVoice 负责生成可选的增强音频，FunASR 负责输出中文句子、句子级起止时间和当前录音内的匿名 Speaker ID。先验证原始音频与增强音频两条路径的效果，再决定是否将增强作为默认前处理。
