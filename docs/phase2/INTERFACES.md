# Phase 2 检索接口与审计

## P2.1 既有能力

- models/clip_encoder.py 在本地加载 CLIP，图像与 query 向量做 L2 归一化。retrieval/video_index.py 将采样帧按行加入 FAISS IndexFlatIP，保存 vectors.faiss 与 metadata.json；旧 search_video 支持多查询、时间范围、排除、去重及多样性，返回最多八帧。段检索需要完整分支排名，因此直接在同一视觉索引上搜全量帧后聚合。
- tools/video_tools.py 保留 budget_full：在频率与帧数约束下覆盖请求区间。帧索引以源 frame_index / fps 映射到秒。该约定适合本次恒帧率回归；可变帧率精确 PTS 尚无全链路保证。原生片段由 Phase 1 解码实际 PTS，clip 的首帧时间可晚于请求起点。
- retrieve_video_frames → tools/video_overview.inspect_window：按源时间生成 contact sheets、VLM 选择面板，返回候选预览。这是一次性定位入口。build_video_index/search_video 继续使用既有 stdio worker、帧索引和返回结构。
- 原视觉缓存用源路径、大小、mtime、采样配置、模型文件元数据及 transformers 版本；读取时检查采样完成及文件存在。新段入口给同一个构建器附加内容 SHA-256，旧调用继续接受原签名。避免把相同大小、相同修改时间的替换视频当作原片。
- models/text_encoder.TextEncoder 原有批大小 10、归一化、远程 Embedding 客户端直接复用；仅增加可选 usage_log。原有 BM25 ToolRetriever 的字段和精确名称规则绑定工具 Schema，本次不引入关键词分支。文档化取自 DrVideo 的视频转可检索文本思想，视觉回读参考 VideoAgent；本阶段止于候选。[DrVideo](https://arxiv.org/abs/2406.12846) · [VideoAgent](https://arxiv.org/abs/2403.10517)

## MCP 操作

| 工具 | 关键参数 | 结果 |
|---|---|---|
| build_segment_index | video_path；mode 为 visual / text / hybrid（默认）；window_seconds=10，interval_seconds=2，max_frames=300；max_caption_segments=8 限制本次尝试段数 | success 返回可查询 index_id；partial 返回已完成数、失败段、模型调用及耗时，重复同参继续。只在完整后发布目录项。 |
| search_segments | index_id，query，mode，top_k=5 | 每个候选给源区间、排名、分数、分支名及各自排名、caption 与 artifact_refs。hybrid 构建可独立运行全部三种查询模式。 |

visual 可独立冷建，无需 Caption/Embedding 服务；该模式 caption 可为空。text 可独立冷建，无需 CLIP。检索返回的是候选，即使某描述流畅或排序第一也需要工具核实。没有目标存在性阈值。区分输出分支名和 Phase 0 系统级基线编号：本文 B1/B2/B3 仅指此次视觉/文本/联合检索。

## 文档、排序与持久化

每个固定半开时间窗口以源视频 0 秒为起点，尾段截到源时长。文档含 video_id、segment_id、start_seconds、end_seconds、caption、source_artifact_refs、caption_model、observation_status、index_version。优先对预算允许的片段执行原生 QA；短段、超预算、原生失败或不完整时以区间均匀帧进行多帧 QA。两种方式共用不含评估信息的通用描述指令，保留生成方式和产物。计量中 caption_attempts 标识业务层尝试；SDK 内部重试次数及未上报 usage 未知。

视觉段分为区间内最高帧余弦，返回该帧路径；无采样帧的段没有视觉名次。文本以归一化 query 与 caption 的内积排序。两路各自按分数降序、段序升序取得一基名次，联合得分为可用分支 Σ 1/(60+rank)，再按同样的确定性规则取 Top-K；两路同时返回时同一段只出现一次。

数据保存在 VIDEOAGENT_OUTPUT_DIR 下的 indexes、segment_indexes、frames 和 clips。video_id 由源相对路径和内容 SHA-256 生成。文档签名含窗口、schema、Caption 模型、Prompt 版本及内容摘要、视觉预算和回退采样数。向量签名包含 Embedding 模型、维度及有序 caption 内容，联合目录引用具体视觉索引版本。逐段落盘，写临时文件后原子替换；同配置构建用文件锁串行。更新 Embedding 可复用成功 caption；改采样可复用文本侧；修改视频、Prompt、窗口或相关视觉预算使对应缓存失效。检索按源内容哈希验证，因此在线延迟包含读源文件。缓存目录属于本系统受信任的本地存储。

注意进程启动和长片 CPU 冷建可能超过 MCP 调用时限；可先离线建库，或缩小每次 Caption 预算，重复调用直至 success。目录存在不代表构建完成，以成功发布的索引目录项为准。

最终接口的 segment_id 由视频身份、窗口长度与段序组成，跨分段配置可区分；窗口末端使用 frame_count/fps 的精度。正式实验开始时的 ID 只含视频身份和段序，尾段使用当时元信息两位小数的时长；两套数据可按 video_id、窗口和段序对应。该元数据修正不改变本次固定窗口内的检索排序或人工真值。最终实现将相同 Caption 内容对应的向量原子发布，并将每次描述尝试按段追加到本地日志，便于中断后核对用量。

建库预算按段计算。已成功段在后续批次跳过；未尝试段优先于重复失败段，失败段保留计数和类型。文本向量阶段失败返回 partial 及 embedding_error，成功 caption 可用于重试。查询返回前检查候选产物存在；源视频在描述过程变化会停止发布。模型实际调用成本以供应商 usage 为准，生成前的裁剪失败只计业务尝试。

### 调用示例

首次调用 MCP build_segment_index 可传以下参数：

```json
{"video_path":"traffic.mp4","mode":"hybrid","window_seconds":10,"interval_seconds":2,"max_frames":300,"max_caption_segments":4}
```

同样的 JSON 可作为标准输入传给 `python -m retrieval.index_worker build_segment_index`。收到 partial 时核对 failed_segments、embedding_error 和预算，再用相同配置继续。收到 success 后，使用返回的 index_id 调用 search_segments：

```json
{"index_id":"<返回的 index_id>","mode":"hybrid","query":"people crossing a street","top_k":5}
```

换为 visual 或 text 即可在同一 hybrid 索引上分别检索；单路建库则只支持对应查询。视觉单路单独发布目录项，即使同视频仍在生成 Caption，也能使用已就绪的 CLIP 索引。
