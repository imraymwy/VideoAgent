# Phase 4 存储与接口

## 现状审计

项目环境为 Python 3.11、deepagents 0.7.46、langgraph 1.2.25、langgraph-checkpoint 4.3.2、langgraph-checkpoint-sqlite 3.1.3。Phase 0 的架构审计对应早期版本。Phase 2 已发布含身份、配置、Caption、候选状态、向量文件引用的 JSON catalog，Phase 3 已发布按任务锁保护的 Exploration JSON 和按 PTS 命名的 JPEG。两者继续负责生成与持久化各自产物。

旧 StateManager 的 VideoRecord 按路径收集帧、metadata、检测和索引。context_selector、context_builder 和 observation_cache 服务旧编排入口。Deep Agents 主入口使用 messages、Todos、StateBackend 文件系统、大工具结果驱逐、SummarizationMiddleware 和原生 Checkpoint。API 注入 SQLite saver，CLI 默认 InMemorySaver。ResourceTracker 原有 Controller/VLM usage、调用、耗时及外部 JSON trace。阶段前缺少版本隔离的证据关联、跨任务取证、原始回答回读和业务上下文预算。阶段前探索 JSON 会丢弃部分验证诊断。

## 视频与证据

默认目录是 VIDEOAGENT_OUTPUT_DIR/memory。SQLite 存 L1 元信息、已登记索引、L3 元数据、任务关联和引用归属。JSON 文件名是内容 SHA-256。文件先原子发布，后登记归属。中断可能留下无引用文件。单机不同进程可重开同一存储。媒体保留原有相对路径；外部移动或删除媒体会影响完整性。没有自动清理媒体。

视频键沿用 Phase 2 相对路径和文件内容 SHA-256 的组合。L1 的 global_memory(video,metadata) 保存调用者提供的元信息或已有概述，读取返回证据状态计数和已登记索引。L2 的 segments(video,index_id) 校验原 catalog 的视频身份并返回原 segment 行。向量文件仍由原索引管理。L3 的 put(video,task,source_tool,query,bounds,model,config,status,observation,media,raw) 返回不可变 evidence_id。相同记录重复写入只追加任务关联。read(video,eid) 返回记录，artifact(video,raw_ref) 回读并校验 JSON 内容摘要。

EvidenceRecord 包含 evidence_id、video_id、start_seconds、end_seconds、source_tool、query、model、observation_config、verification_status、observation、artifact_refs、raw_ref、created_at、related_task_ids。来源工具决定区间含义。探索窗口是请求的源区间；逐帧绑定看 raw.row.samples 的 pts、timestamp_seconds 和媒体路径；原生片段看 evidence.source_interval_seconds。直接图像工具沿用上游的时间精度。无法绑定的轨迹时间为 null。工具错误用 error；候选、模型观察、歧义、条件排除分别用 candidate、observed、uncertain、rejected。完整工具响应、请求 ID 和校验问题在原始 JSON 中。历史归档不能补回当时丢弃的原始文本。

MCP read_video_memory(video_path,reference,kind,offset,limit) 提供 global、segments、evidence、artifact 四种视图。global 可传空引用。响应含 JSON 字符串切片、offset、total、video_id。分页单位是字符。工具根据当前文件重算身份，拒绝跨版本引用。读取证据后的 raw_ref 可用于取下一层。

observe_interval 增加可选 reuse，默认 false 保持独立观察。true 时按视频、工具、原问题、模型、区间和配置精确查找。存在冲突或非 observed 记录时重新观察；媒体缺失时重新观察。若复用成功，仅登记引用和已探索区间，记录 avoided_visual_calls；原始来源 request_id 保留，新调用 usage 为空。相同任务内继续沿用 Phase 3 已有缓存。原 E0/E1/E2 和检索排序未调整。

## 会话、任务和上下文

SessionMemory 维护会话当前路径、版本及每个版本的原生 graph thread。每次请求重验文件身份。旧 thread 保留历史，回到相同版本可恢复；旧版会话的无版本历史仍在原 Checkpoint 中，首次绑定版本时使用独立 thread。删除会话一并清除其版本 thread。视频证据生命周期独立于会话。原生 SQLite Saver 持久化 messages、Todo 状态、history_tasks 和 task_memory。任务保存目标、状态、执行步骤、未决事项、证据 ID、探索引用和资源 Trace。answered 指产生回答；未决事项的自动语义判定留待人工。CLI 默认 Saver 的恢复限于进程存活期间。

Controller 默认预算 VIDEOAGENT_CONTEXT_TOKENS=8192、大结果阈值 VIDEOAGENT_TOOL_RESULT_TOKENS=2048。阶段保留 SDK 原生摘要中间件；业务层在模型调用前测量当前投影，完整保留系统、当前任务和未决要求，结构化保留 Todos、证据 ID 和资源。超限时外存历史，记录轮数、最近历史目标摘录和回读引用。如果必要内容仍超限则 partial 结束。大观察状态和专家 JSON 可由引用分页回读。预算采用本地 UTF-8 序列化字节/4 上取整。事件 context 记录系统、schema、对话、任务、工具、回读记忆和摘要的估计；每个模型回调记录 provider 实际 usage（如上报）。SDK 及供应商封装可能产生差额。历史摘录无额外模型调用；它不能替代语义充分性评测。
