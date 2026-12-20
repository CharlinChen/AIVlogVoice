# AIVlogVoice 需求拆解与技术框架设计（讨论稿）

> 状态：需求拆解 + 框架方案，已与需求方对齐 7 项决策。
> 权威层级：`docs/requirements/原始需求.md`（需求） > `docs/design/`（详细设计） > 本文（讨论记录）。
> 本文是设计文档的输入与背景记录，不替代 `docs/design/` 下的最终设计。

## 1. 确认的决策

| # | 问题 | 决策 |
|---|---|---|
| 1 | “超分”语义 | **响度归一 + 频谱超分两者都要**（见 `docs/design/01` §5、§6） |
| 2 | 导出格式 | **JSON**（见 `02` §4.7、`04`） |
| 3 | MP3 编码 | **DVD 质量**：`libmp3lame` VBR `-q:a 4`（约 165 kbps 平均），采样率 48 kHz（见 `01` §5.4） |
| 4 | 编辑重处理 | **只处理片段**：从原始音频（降噪前）切出该片段，重新降噪+ASR；不检查说话人，沿用原 speaker_id，用户可手动纠正（见 `01` §8） |
| 5 | 前端形态 | **纵向列表**：无横向时间轴轨道；一行 = 播放按钮 + 时间轴点/时间范围 + 说话人 ID + ASR 文本（+ 编辑入口）（见 `04`） |
| 6 | 增强/超分模型 | **可配置**（profile/配置项），见 `01` §5、`02` §4.6 |
| 7 | 任务队列/存储 | 内存队列 + 文件工作区可接受；重启后 queued/running 任务标记 interrupted，可重试（见 `01` §7、`02` §4.4） |

## 2. 需求拆解

### 2.1 功能需求 → 能力点

| # | 需求 | 能力点 |
|---|---|---|
| F1 | Web 前端页面 | SPA：上传页、工作区片段页、片段编辑页（独立页面） |
| F2 | 上传音频，音频及过程文件存后端文件夹 | 流式上传 + 每任务独立工作区目录 |
| F3 | 后端降噪、人声增强、ASR，本地模型 + GPU | ClearerVoice 增强/超分 + FunASR（VAD/Paraformer/CT-Punc/CAM++ 聚类） |
| F4 | 演示 demo，无需登录 | 无鉴权；本机/内网；目录穿越与上传大小校验 |
| I1 | 上传音频（≥2h），自动生成工作区，互相隔离 | 任务 ID = 工作区 ID；跨任务不共享可变状态 |
| I2 | 上传后自动处理，前端进度条 | 后台串行 worker + 阶段进度 + 前端轮询 |
| I3 | ASR 结果带时间轴与说话人 ID | 毫秒级 start/end + 匿名 speaker_id |
| I4 | 按说话人拆成多份高质量 mp3，不同说话人不同文件夹 | 片段切分 + 分说话人目录 + 音量自适应（响度归一） |
| I5 | 说话人距离不一致，自适应放大音量（超分） | 每片段响度归一（增益+限幅）+ 频谱超分（16k→48k 带宽扩展） |
| I6 | 片段按时间顺序展示、可按说话人筛选；时间轴点、说话人 ID、ASR 文本、播放按钮一行 | 纵向片段列表 + 说话人筛选 + 行内播放器 |
| I7 | 低置信度、疑似无人声片段也展示，从上到下连续 | 连续时间轴：speech / low_confidence / non_speech，覆盖 0~总时长 |
| I8 | 可编辑说话人 ID、ASR 文本；可切取原始录音（降噪前）单独重降噪+ASR（点击编辑弹出单独页面）；保存回写存储 | 编辑页 + 片段级局部重处理任务 + 原子写回 result.json |
| I9 | 检查完导出文件：说话人 ID、ASR 文本、对应片段音频文件名 | 导出 JSON 文件 |

### 2.2 隐含需求

- 任务状态可见（queued/running/done/failed/interrupted）、失败可重试
- 单 GPU 串行调度，避免显存争用
- 2h+ 长音频分段处理、时间偏移正确合并回原时间轴
- 工作区清理/删除

## 3. 关键技术点

### 3.1 长音频管线

- **上传**：分块流式写盘，ffprobe 校验与时长读取，磁盘空间校验
- **预处理**：保留原始文件；生成模型输入 16k 单声道 WAV（48k 需要时另出）；记录采样率与时长、裁剪偏移
- **增强/降噪**：ClearerVoice 分段推理，段间带重叠；输出长度与输入不一致时做时长对齐校验，时间戳仍以原始时间轴为基准
- **ASR**：FunASR AutoModel（`fsmn-vad` + `paraformer-zh` + `ct-punc` + `cam++`，`spk_mode="punc_segment"`）；`batch_size_s` 控显存；cluster 结果映射为匿名 speaker_id
- **归一化**：兼容 `text`/`sentence`、毫秒单位、过滤 `end<=start`/越界/空文本
- **时间轴必须回到原始媒体**：所有偏移合并后最终映射原始 `[0, duration]`

### 3.2 片段切分与输出

- **连续时间轴**：按 start 排序，间隙（超过合并阈值）生成 `non_speech` 片段；低置信/ASR 失败片段保留为 `low_confidence`（或 `non_speech` 标注），保证首段 start=0、末段 end=duration、相邻无缝
- **响度归一**：每片段测 RMS/LUFS（`ffmpeg loudnorm` 或 `ebur128`），按目标响度算增益，加峰值限幅（-1 dBTP）、增益上下限；静音片段跳过
- **频谱超分**：ClearerVoice `speech_super_resolution` 模型（16k→48k，具体模型名通过配置提供；因模型需验证按配置选定，文档给默认值 + 备选），对片段做带宽扩展；与响度归一的先后顺序（超分→响度归一）在配置中可调
- **MP3 编码**：`ffmpeg -c:a libmp3lame -q:a 4 -ar 48000`（DVD 质量 VBR）
- **目录**：`output/speakers/<speaker_id>/<segment_id>.mp3`；无语音/无说话人（`speaker_id=null`）放 `output/non_speech/`

### 3.3 异步任务

- 内存队列（`queue.Queue`） + 单 worker 线程/进程；GPU 模型只在 worker 加载
- 阶段：`preprocess → enhance → super_resolution → asr → normalize → contiguity → split → finalize`
- 进度：按阶段权重 + 阶段内按已处理音频时长比例；写 `progress.json`，前端轮询 `GET /api/tasks/{id}`
- 重启恢复：启动时把 `queued/running` 任务标 `interrupted`，允许手动重试

### 3.4 片段编辑与局部重处理

- 编辑页：修改 speaker_id / text；保存 PATCH 更新 `result.json`，speaker 变更时移动/重编码目录内文件
- 重处理：按 `start_ms/end_ms`（可微调）从 `original/` 切 WAV → 入队局部任务 → 对该片段执行 `enhance → (super_resolution) → asr` → 更新 text/confidence/kind、重新编码 mp3 → 回写
- 说话人：不重跑聚类，沿用原 `speaker_id`；用户可后续手动改成任意已有/新 speaker

### 3.5 存储

- 每任务工作区目录为存储，无数据库；`result.json` 为单一事实来源
- 原子写（临时文件 + `os.replace`）；工作区锁（同任务串行编辑/重处理）
- 对话/讨论详见 `docs/design/02-framework.md`

### 3.6 前端

- 纵向列表（无横向轨道），行内展示：播放按钮、时间轴点/范围、说话人 ID、ASR 文本、编辑入口；长文本可展开
- 说话人筛选（含 low_confidence/non_speech 标记）
- 独立编辑页：编辑表单 + “切取原始片段并重处理”按钮 + 结果刷新 + 片段试听

### 3.7 本地模型与配置

- 配置项：增强模型、超分开关/模型、ASR 模型组合、采样率、目标响度、MP3 VBR 参数、说话人上限等；profile 切换
- 模型懒加载 + 显存清理；模型下载缓存目录可配

### 3.8 演示安全

- 绑定 127.0.0.1/内网；上传扩展名与大小限制；文件名清洗；路径规范化并校验在工作区内；下载/播放只服务工作区内文件

## 4. 参考方案与开放风险

- 参考 `docs/discussion/vlog_audio_processing_solution.md`（ClearerVoice + FunASR 组合）
- 超分模型具体名称与显存开销需实测验证，配置化以规避选型不确定
- 增强/超分/ASR 对长音频耗时、显存峰值需以 2h 样本实测（见 `docs/design/01` §10）

## 5. 文档索引

- `docs/design/00-overview.md`：总览、需求映射、架构总图、数据流、模块清单
- `docs/design/01-audio-pipeline.md`：音频处理管线（预处理/增强/超分/响度/ASR/归一化/连续化/切分/编辑重处理）
- `docs/design/02-backend-framework.md`：后端框架（FastAPI、任务队列、工作区存储、API 契约、配置）
- `docs/design/03-frontend.md`：前端设计（页面、组件、交互、状态）
- `docs/design/04-data-model-and-export.md`：数据模型、result.json schema、导出格式
- `docs/design/05-deployment-and-testing.md`：部署、环境、演示安全、测试与验证计划
