# 页面与 API 参考

[返回首页](../README.md)

## 页面路由

| 页面 | 路径 |
|---|---|
| 上传与任务列表 | `/` |
| 片段列表 | `/tasks/:taskId` |
| 导出校验 | `/tasks/:taskId/review` |
| 片段编辑与时间轴 | `/tasks/:taskId/segments/:segmentId` |

旧的片段地址后缀 `/timeline` 会跳转到片段编辑页。路由定义见 [frontend/src/main.ts](../frontend/src/main.ts)。

## API 概览

统一前缀 `/api`，错误格式 `{ "error": { "code", "message", "detail" } }`。接口实现见 [backend/api](../backend/api)。

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/tasks` | multipart `file` 上传并建任务 → 201 `{task_id, status, filename}` |
| GET | `/api/tasks` | 任务列表（按创建时间倒序，含进度） |
| GET | `/api/tasks/{id}` | 任务详情（状态、阶段、进度、operations） |
| DELETE | `/api/tasks/{id}` | 删除工作区（queued/running 或有运行中 operation 时 409） |
| POST | `/api/tasks/{id}/retry` | 重试 failed/interrupted 任务 → 202 |
| GET | `/api/tasks/{id}/result` | 读取 result（每段附 `audio_url`） |
| GET | `/api/tasks/{id}/segments/{seg}` | 单片段（含 speakers、audio_url） |
| PATCH | `/api/tasks/{id}/segments/{seg}` | 修改 `text`、`speaker_id` 或 `review` |
| POST | `/api/tasks/{id}/segments/{seg}/repartition` | 提交原片段快照 `before` 和连续分块 `blocks`。新边界默认 `needs_review`，手动指定分类时在对应块传 `review_override: true` 和 `review` |
| POST | `/api/tasks/{id}/segments/{seg}/reprocess` | 从原始片段重处理 → 202 `{op_id}` |
| GET | `/api/tasks/{id}/segments/{seg}/audio` | 播放片段 MP3（支持 Range） |
| GET | `/api/tasks/{id}/segments/{seg}/original-audio` | 试听原始录音，传 `neighbors=true` 包含前后相邻块 |
| POST | `/api/tasks/{id}/timeline/speaker_recluster` | 对当前片段输出音频重聚类 → 202 `{op_id}` |
| POST | `/api/tasks/{id}/timeline/speaker_recluster/{op_id}/apply` | 用 `segment_ids` 接受所选建议，或用 `accept_all: true` 接受全部 |
| POST | `/api/tasks/{id}/timeline/segment_optimize` | 提交 `short_gap_ms` 和重处理 `options` → 202 `{op_id}` |
| POST | `/api/tasks/{id}/timeline/speaker_postprocess` | 批量重新后处理 → 202 `{op_id}` |
| GET | `/api/operations/{op_id}` | 查询单片段重处理、重聚类或分段优化的状态和结果 |
| GET/POST | `/api/tasks/{id}/speakers` | 说话人列表 / 新建 |
| PATCH | `/api/tasks/{id}/speakers/{speaker_id}` | 修改显示名 |
| POST | `/api/tasks/{id}/export` | 导出 JSON → 201 `{filename, download_url, segment_count}` |
| POST | `/api/tasks/{id}/export-review` | 传入文件名前缀 `speaker` 和已通过的 `segment_ids`，生成 ZIP → 201，返回下载地址和片段数 |
| GET | `/api/tasks/{id}/exports/{filename}` | 下载导出文件 |
| GET | `/api/config` | 前端可用的配置子集（profile、阈值、limits） |
