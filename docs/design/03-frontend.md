# 03 前端设计

技术栈：Vue 3 + Vite + TypeScript（可换 React，契约不变）；无 UI 库强依赖，可用 Element Plus 或自研轻量组件。
API 基础：同源 `/api`（开发期 Vite proxy 到 `http://127.0.0.1:8000`）。

## 1. 页面与路由

| 路由 | 页面 | 说明 |
|---|---|---|
| `/` | 上传页 / 任务列表 | 上传音频 + 查看全部任务与处理进度 |
| `/tasks/:taskId` | 工作区片段页 | 片段纵向列表、筛选、播放、进入编辑 |
| `/tasks/:taskId/segments/:segmentId` | 片段编辑页 | 独立页面：改文本/说话人、原始片段重处理 |

深链可直接打开（history 模式需后端 SPA fallback 返回 `index.html`，见 05）。

## 2. 上传页 `/`

```
┌──────────────────────────────────────────────┐
│  AIVlogVoice                                 │
│  ┌────────────────────────────────────────┐  │
│  │  拖拽音频文件到此处，或点击选择          │  │
│  │  支持 wav/mp3/m4a/flac…  可处理 2h+ 长音频 │  │
│  └────────────────────────────────────────┘  │
│  预处理（降噪/人声增强）: [✓] 勾选后先降噪再识别   │
│  ASR 方案:  (●) VAD+ASR（FunASR）   ( ) MOSS     │
│  vLLM 服务: [未运行]  [停止 vLLM 服务]（MOSS 任务开始后自动拉起常驻） │
│  [上传进度条  XX%]  （上传中）                 │
│                                              │
│  任务列表                                      │
│  ┌────────────────────────────────────────┐  │
│  │ vlog_001.wav  02:15:30   [处理中 58%]   │  │
│  │   ▓▓▓▓▓▓▓▓▓▓▓░░░░░  ASR 识别中 (42%)    │  │
│  │ [进入]                                  │  │
│  ├────────────────────────────────────────┤  │
│  │ vlog_002.wav  00:12:10   [已完成] [进入]│  │
│  └────────────────────────────────────────┘  │
└──────────────────────────────────────────────┘
```

- **任务级选项（06 §1）**：上传区下方的控件，「预处理（降噪/人声增强）」复选框（默认勾选 = `enhance: true`；取消勾选则跳过降噪，ASR 与切分用原始音频）与「ASR 方案」二选一单选（`VAD+ASR（FunASR）` / `MOSS`，默认 VAD+ASR）。随上传请求以 multipart 字段 `enhance`（`"true"|"false"`）与 `asr_engine`（`"funasr"|"moss"`）提交，写入 `task.json.options`。选项在任务完成后回显在任务行（如 `MOSS · 降噪开`）。
- **vLLM 服务控件**：`GET /api/moss/status` 轮询（页面可见时 2s）；显示状态（`stopped` 未运行 / `starting` 启动中 / `running` 运行中 / `stopping` 停止中）。「停止 vLLM 服务」按钮 → `POST /api/moss/stop`（有任务运行时 409 `moss_busy` 则 toast 提示）。MOSS 任务开始处理后服务自动拉起并常驻；若之后选择 VAD+ASR 上传新任务，后端开始执行该任务时会自动销毁 vLLM 服务释放显存（前端状态随之刷新）。
- 上传：`POST /api/tasks`（`XMLHttpRequest` 或 `fetch` + 上传进度事件）。上传完成立即出现在任务列表，开始 1s 轮询 `GET /api/tasks`（页面可见时轮询，隐藏时 5s）。
- 任务行展示：文件名、时长、状态标签（排队/处理中/已完成/失败/已中断）、进度条（`overall_percent` + 阶段文字 `stage` 中文化）、失败原因（`error` + 重试按钮）、进入工作区按钮。
- 失败/中断任务：按钮 `重试`（`POST /api/tasks/{id}/retry`）、`删除`（`DELETE /api/tasks/{id}`，确认框）。
- 支持拖拽、多选文件逐个上传（串行或并发 2 个）；上传中显示单文件上传进度与取消（取消则 abort 请求并通知后端清理临时文件）。

## 3. 工作区片段页 `/tasks/:taskId`

### 3.1 页面结构

```
┌────────────────────────────────────────────────────────────────┐
│ ← 返回   vlog_001.wav · 02:15:30 · [已完成]                     │
│ 说话人筛选: [全部 ▾]  导出 JSON   (处理中时显示进度条)            │
├────────────────────────────────────────────────────────────────┤
│ [▶]  00:00:01.200 – 00:00:03.500   [speaker_0]  今天我们来测试…  [编辑]│
│ [▶]  00:00:03.500 – 00:00:04.100   [无语音]     —              [编辑]│
│ [▶]  00:00:04.100 – 00:00:06.800   [speaker_1]  看起来效果不错。 [编辑]│
│ [▶]  00:00:06.800 – 00:00:08.900   [speaker_0?] ⚠ 低置信 · 文本   [编辑]│
│ ...                                                            │
└────────────────────────────────────────────────────────────────┘
```

### 3.2 片段行（`SegmentRow`）——一行四项

严格按需求“时间轴点、说话人 id、ASR 文本、音频播放按钮放一行”：

| 列 | 内容 | 说明 |
|---|---|---|
| 播放 | `▶ / ⏸` 按钮 | 点击播放/暂停当前片段；同一时刻只播一个（切换即停止上一个）。播放中显示进度细条或按钮变为停止；播完自动复位 |
| 时间轴点 | `mm:ss.S` 起点（短格式 `00:01.2`） | 显示 `start_ms`；悬停 tooltip 显示起止范围；部分时长显示跨度；这是“时间轴点”的呈现 |
| 说话人 ID | 标签 `speaker_0` | `speaker_id=null` 时显示 `无语音`/`未知`；低置信片段带 `低置信` 标记；点击标签可快速筛选该说话人（可选） |
| ASR 文本 | 文本（单行省略，点击展开/收起） | `non_speech` 显示 `（无语音）` 灰字；文本超长最多两行省略，点击展开 |
| 编辑 | 右侧 `编辑` 图标按钮 → 跳转编辑页 | 属于行尾操作，不破坏“四项一行”布局（桌面端右侧固定，窄屏换行） |

- `low_confidence` 视觉区分：浅黄底/左侧色条 + `低置信` 徽标；`non_speech`：灰底 + `无语音` 徽标；`speech` 正常。
- 不同说话人标签颜色按 `speaker_N` 稳定映射（哈希到 8 色调色板）。
- 行高固定，虚拟滚动（>300 行启用，如 `vue-virtual-scroller` 或简单分页/窗口化），保证千级片段流畅。

### 3.3 说话人筛选

- 下拉/横向 chips：`全部`、`speaker_0`、`speaker_1`…、`未知/无语音`（`speaker_id=null`）、`低置信`（快捷筛选 `kind=low_confidence`）。
- 筛选仅前端过滤（数据已在内存），列表仍按时间顺序从上到下。
- 筛选时显示“当前显示 N / 总 M 条”。
- 筛选状态放入 URL query（`?speaker=speaker_0`），刷新/返回保持。

### 3.4 完成前状态

- 任务未完成（queued/running）：页面顶部显示进度条和阶段文字；片段区为空（或隐藏），完成后自动拉取 `GET /api/tasks/{id}/result` 并展示。
- 失败/中断：显示错误信息 + 重试按钮。
- 轮询：工作区页在任务未完成时 1s 轮询 `GET /api/tasks/{id}`；完成后停止。

### 3.5 导出

- 顶部 `导出 JSON` 按钮：`POST /api/tasks/{id}/export` → 得到 `download_url` → 触发浏览器下载。导出后提示“已导出 N 条片段”。
- 可选预览导出内容（弹窗显示前几条 + 下载按钮）。

### 3.6 播放

- 使用单个全局 `HTMLAudioElement` 实例管理播放（`audioUrl = /api/tasks/{id}/segments/{seg}/audio?v=<file_rev>`），播放时更新 `playingSegmentId`，行高亮。
- 播放失败（404）时提示“音频文件缺失”。
- 切换到其他页面/离开列表时停止播放。

## 4. 片段编辑页 `/tasks/:taskId/segments/:segmentId`

独立页面（“点击编辑弹出单独页面”）：

```
┌────────────────────────────────────────────────────────────┐
│ ← 返回片段列表                                               │
│ 片段 seg_0003 · 00:04.100 – 00:06.800                        │
│                                                            │
│ [▶ 试听当前片段]                                              │
│                                                            │
│ 说话人 ID:  [ speaker_1 ▾ ]  （可输入新建，如 speaker_1）      │
│ ASR 文本:                                                   │
│ ┌────────────────────────────────────────────────────────┐ │
│ │ 看起来效果不错。                                         │ │
│ └────────────────────────────────────────────────────────┘ │
│ [保存修改]                                                    │
│                                                            │
│ ── 从原始录音重新处理此片段 ──                                 │
│ 原始时间范围: [00:00:04.100] – [00:00:06.800]  （可微调，毫秒） │
│ 说明: 将从降噪前的原始录音中切取该片段，重新执行降噪/超分与 ASR， │
│       说话人沿用当前设置，可保存后手动纠正。                    │
│ [从原始录音重新处理]   （处理中显示进度）                       │
│                                                            │
│ 元信息: 类型=speech · 置信度=0.92 · 增益=+3.5dB · 状态=未修改   │
└────────────────────────────────────────────────────────────┘
```

### 4.1 交互

- 进入页面：`GET /api/tasks/{id}/result` 找到 segment（或专用 `GET /api/tasks/{id}/segments/{seg}` 返回单段，推荐增加），回填表单；同时请求 `GET /api/tasks/{id}/speakers` 填充下拉选项（含“新建说话人”选项输入）。
- 试听：播放当前片段 mp3。
- **保存修改**：`PATCH /api/tasks/{id}/segments/{seg}` 传 `{text, speaker_id}`（仅变更字段）；成功后更新页面数据并 toast；后端可能移动了文件、更新了 `file_rev`。
- **从原始录音重新处理**：
  1. 可修改起止时间（前端校验 `end > start`、范围在 `[0, audio_duration_ms]`；相对原片段边界的外扩上限由后端校验并返回错误提示）；默认原值。
  2. 点击按钮 → `POST /api/tasks/{id}/segments/{seg}/reprocess` 传 `{start_ms, end_ms}`（若表单有未保存的 text/speaker 也一并传入？——**约定：重处理不自动保存编辑文本**，仅提交时间边界；用户编辑文本/说话人需先点“保存修改”，重处理完成后返回的新文本/说话人按后端结果回填。为避免困惑，页面在重处理前提示“未保存的修改将丢失”若有脏字段）。
  3. 得到 `op_id`，轮询 `GET /api/operations/{op_id}`（500~1000ms）展示阶段进度（切取原始片段 → 降噪 → 超分 → ASR → 编码）。
  4. `done`：重新拉取 segment 数据回填（新 text、confidence、gain_db、audio_file 版本）；试听按钮播放新音频。
  5. `failed`：显示错误，原片段保持不变，可重试。
- 重处理进行中：禁用保存和再次重处理按钮；离开页面不影响后台任务（返回列表时该行在操作完成后刷新——列表在存在运行中 operations 时 1s 轮询 task 详情并在 `operations` 全部结束后拉 result）。
- 未保存离开：浏览器 `beforeunload` 提示（可选）。
- 显示 BGM 无关：`non_speech`/`low_confidence` 片段同样可以进入编辑页且可重处理（重处理后按新 ASR 结果判 kind）。

## 5. 状态管理

- 轻量：`Pinia` 或组件内 composable；无需持久化容器。
- API 层：`src/api/client.ts` 统一封装 fetch、错误提示、超时；`src/api/tasks.ts`、`segments.ts`、`operations.ts`、`moss.ts`（`getMossStatus()` / `stopMossService()`）。
- 轮询 composable：`usePolling(fn, intervalMs, shouldContinue)`，页面卸载停止。
- 类型：从 04 的 JSON schema 手写 TS 接口（`src/types.ts`）：Task、TaskDetail、Result、Segment、Speaker、Operation、MossStatus（`{state, base_url, pid, model, error}`）。

## 6. 组件清单

```text
frontend/
  index.html
  vite.config.ts           proxy /api -> 127.0.0.1:8000
  src/
    main.ts, App.vue, router.ts
    api/ client.ts, tasks.ts, segments.ts
    types.ts
    composables/ usePolling.ts, useAudioPlayer.ts
    views/
      UploadView.vue
      WorkspaceView.vue
      SegmentEditView.vue
    components/
      UploadDropzone.vue
      TaskList.vue / TaskRow.vue
      ProgressBar.vue
      SpeakerFilter.vue
      SegmentList.vue / SegmentRow.vue
      AudioPlayerButton.vue
      SpeakerTag.vue
      OperationProgress.vue
    utils/ format.ts (ms -> mm:ss.S, 时间范围格式化, 颜色哈希)
    styles/
```

## 7. 状态与错误处理

| 场景 | 处理 |
|---|---|
| 上传超限 413 / 磁盘 507 | toast 显示后端错误消息 |
| 任务失败 | 列表/工作区显示错误 + 重试 |
| 轮询网络错误 | 连续 3 次失败后暂停并显示“连接中断，重试” |
| 片段音频 404 | 行内提示“音频缺失”，不崩溃 |
| PATCH 409（重处理锁） | 提示“该片段正在重新处理，请稍后再试” |
| 页面刷新丢失轮询 | 路由重新进入时重新获取 task 状态，若 running 继续轮询 |

## 8. 响应式与桌面优先

- 桌面优先（演示场景 1280px+）；<900px 时片段行编辑按钮换到行尾图标、文本换行。
- 深色模式不作为必须项。

## 9. 与需求逐条对照（前端）

| 需求 | 实现 |
|---|---|
| 上传自动建工作区、进度条 | UploadView + 轮询 |
| 片段按时间从上到下、按说话人筛选 | WorkspaceView + SpeakerFilter |
| 时间轴点、说话人 ID、ASR 文本、播放按钮一行 | SegmentRow 列布局 |
| 低置信/无人声也展示、连续 | 全量 Segments，徽标区分 |
| 编辑说话人/文本、切取原始片段重处理、保存回写 | SegmentEditView |
| 导出 | 导出 JSON 按钮 |
