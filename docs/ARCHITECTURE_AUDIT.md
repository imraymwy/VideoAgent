# VideoAgent v2.0 架构审计

**Phase 0 · 2026-12-16 · 待人工验收**

CLI 与 FastAPI 已使用 Deep Agents 和 MCP。影响后续对照有效性的首要问题是评估入口仍使用旧 Agent，历史 Trace 使用旧工具契约，任务级 Trace 漏计 VLM。现有视觉检索、专家工具、Checkpoint 和测试均有可复用实现。本次只保存基线、测试和审计文档。

## 1. 冻结对象与复现边界

实际读取的是根目录 **AGENT.md**、docs/ARCHITECTURE.md 与 docs/DEVELOPMENT_ROADMAP.md。根目录缺少规范引用的复数文件名 AGENTS.md。现有单数文件对 Deep Agents、MCP、职责分离、通用设计、证据、资源和阶段验收的要求与另外两份文件一致；规范文件身份待人工确认。

| 对象 | 冻结内容 |
|---|---|
| 代码 | master，HEAD 为 13c1eec38c94c2c60554b02706b1df1310cf9077。审计开始时已有 21 个跟踪文件变化和 6 个未跟踪文件。后者包含实际 Deep Agents 入口、总览实现、新测试和三份依据文件。 |
| 工作树恢复 | 在独立 checkout 检出该提交，于仓库根目录执行 `git apply --binary /path/to/phase0/worktree.patch`，再执行 `tar xzf /path/to/phase0/untracked-baseline.tar.gz`。归档保留审计前路线图。补丁已通过对当前工作树的反向适用性检查。 |
| 配置与依赖 | 本地 .env 中模型为 qwen-plus、qwen3-vl-plus，YOLO11n、CLIP 均使用 CPU。凭据由环境提供。requirements.txt 固定 deepagents 0.7.46、langgraph 1.2.25、mcp 1.30.0、av 16.1.0；Dockerfile 使用 requirements.txt；另有 API、Docker、AutoDL 和历史快照清单。 |
| 数据与资产 | 视频、模型权重、标注、评估集的 SHA-256 见清单。大文件保留原位；在其他机器复现需提供匹配文件。运行中的 SQLite、缓存及私有凭据未打包。 |
| 验证边界 | 使用本机 videoagent Conda 环境、Python 3.11。验证了选定离线测试、真实 stdio 工具调用与重连。全量测试、容器重建及当前工作树的在线模型效果本轮未验证。 |

附件：[基线清单](phase0/manifest.json)、[工作树补丁](phase0/worktree.patch)、[新增源文件归档](phase0/untracked-baseline.tar.gz)、[环境依赖](phase0/environment.txt)。

## 2. 目录、依赖方向与架构对应

| 目标与当前状态 | 当前实现与执行路径 | 冲突、影响及建议迁移阶段 |
|---|---|---|
| Application · 共用入口已实现，端到端一致性待验 | frontend/src 的 React 界面通过 FastAPI/SSE 访问 api/main.py；run_manager 管理队列、事件、取消，agent_service 按会话取得 VideoDeepAgent。main_dynamic.py 启动 MCP 后调用同一 Agent 类。 | CLI 默认 InMemorySaver，API 注入持久化 Checkpointer。P7 比较相同输入、断线及取消时的结果。 |
| Deep Agents Controller · 部分实现、需调整职责 | agent/deep_agent.py 使用 create_deep_agent、原生状态和规划、模型/工具调用限制；VideoState 添加 active_video，frame_handoff 管理合法帧交接。模型经 models/langchain_llm 创建，系统指令来自 config/prompts 和构造器。 | OverviewEvidence 按问题关键词强制执行检索、第一候选补采、验证；提示含弹射及特定动作判断。影响开放任务规划与独立评估。P3/P5 复用通用工具，把切换候选、重访和停止交回 Controller。本轮保留原状。 |
| 历史编排 · 保留对照 | main.py、main_mcp.py 及 agent 下 simple、react、graph、mcp、dynamic 工作为历史路径；subtask_plan、goal_tracking、tool_state、task_control 等支撑旧控制流程，部分解析函数仍被新入口复用。 | evaluation/live.py 构造 DynamicToolAgent。旧评估分数不能直接代表 Deep Agents。旧 b0–b3 配置也与路线图 B0–B3 含义不同。P5 对齐执行入口并标明实际 Controller。无删除旧代码的依据。 |
| MCP · 静态业务工具已实现，契约部分实现 | clients/mcp_connection_manager 管理 stdio 会话、重连与有限重试；mcp_servers/vision_server 适配 tools、retrieval。Controller 用 StructuredTool 暴露已发现工具。retrieval/tool_retriever 支撑历史动态工具选择。 | Deep invoke_mcp 主要依据 ToolMessage.error 或 payload.error 分类；业务 uncertain、缺帧和成功执行可能共用成功事件。P1/P6 保留旧字段，分开记录执行与观察状态。 |
| Visual Understanding · 单图/多帧已实现，原生视频未实现 | tools/vision_tools → models/vlm，最多 8 张带实际时间的图，返回逐帧观察、缺失项、模型、usage 和耗时。当前 MCP 要求 image_paths、timestamps、question；总览已独立为 retrieve_video_frames。 | 历史 VQA(video_path, question) 无法原样重放。P1 验证独立片段裁剪、连续视频 API、源时间映射和成本；对旧调用记录契约版本。 |
| Video RAG · 视觉已实现，文本与融合未实现 | retrieval/index_worker、video_index 调用 tools/video_tools 和 models/clip_encoder，以 FAISS IndexFlatIP 检索。支持区间过滤、多查询、多样性与排除帧。缓存检查源路径/大小/mtime、采样参数、模型文件元数据、transformers 版本、向量和帧文件。 | 路径和文件元数据不等价于内容校验。工具描述 embedding 与视频片段文本索引用途不同。P2 补带来源 caption、文本向量、BM25、融合及缓存失效测试。 |
| Video Exploration · 部分实现、需解耦 | tools/video_tools 提供时间点、区间与局部采样。tools/video_overview.inspect_window 通过 PyAV 解码时间、组成每张最多 24 格预览，VLM 选至多 8 个候选。Deep 中间件可对第一候选再采样核实。 | 首选错误会集中消耗预算；缺少任务级候选更新、已探索区间和排除范围。候选 cue 仅供定位。P3 复用原语比较全局覆盖、多候选、局部连续证据。 |
| Vision Experts · 检测、跟踪和裁剪已实现，OCR 未实现 | tools/detection_tools、tracking_tools、artifact_tools、image_tools 对接 models/detector、YOLO、ByteTrack、OpenCV。检测结果可落盘分页读取。 | 轨迹 ID 不能证明跨镜头身份，模型计数只能作为同配置回归参考。OCR 属可选扩展。 |
| Memory · 会话持久化已实现，分层视频记忆未实现 | storage/session_store、api/session_manager、runs/sessions/checkpoints SQLite、thread_id 管理会话与恢复；outputs 保存帧、索引、检测产物；memory/ 尚无服务实现。 | 缺少按 video_id 持久组织的 Global/Segment/Evidence、证据冲突与摘要失效。原生状态尚未统一关联目标、未解决项、证据与已探索区间。P4 扩展已有存储与状态。 |
| Context Engineering · 部分实现 | agent/context_builder、context_selector、observation_cache 支撑旧路径；Deep 使用 SDK 消息和文件能力；业务工具可用文件引用回传大产物。 | 现有旧路径测试无法验证 Deep 压缩后的目标、Todos、证据保留。P4 验证压缩前后回读、跨任务复用和跨视频隔离。 |
| Runtime · 部分实现 | observability/resource_tracker、Deep ModelTrace、MCP manager 和 api/run_manager 分担 Trace、重试、恢复、上限与取消。Deep 默认 48 次模型调用、120 次工具调用、900 秒硬超时，可由环境覆盖。 | 缺软截止、统一任务预算、费用画像及带证据的 partial 终态；中间件直接发起的业务调用也需核对预算覆盖。P1 采集、P5 验恢复、P6 做任务级预算。 |
| 基础设施 · 部署定义已实现 | data/videos、weights、outputs、logs、config 分别承载输入、权重、产物、日志和提示；tools/path_utils 校验访问路径。Dockerfile 安装 FFmpeg 并启动单 worker uvicorn；compose 启动前后端、挂载 data/outputs/models。 | compose 的 GPU reservation 位于 frontend；部署能力与资源配置待 P7 实机复验。 |

## 3. 工具冻结与最小兼容契约

实际 FastMCP 枚举得到 11 个工具。完整描述、字段类型、必填项和默认值可用于以后逐字段比对。[工具 Schema](phase0/tools.json)

| 接口 | 输入 → 当前结果 |
|---|---|
| get_video_info | 视频路径 → 时长、帧数、fps、分辨率 |
| extract_frames / extract_frame_at_timestamp | 区间、模式、预算或指定时间 → 帧路径和实际时间 |
| retrieve_video_frames | 视频、query、可选区间 → 预览产物、候选帧与 cue |
| visual_question_answer | 图像列表、时间列表、问题 → 逐帧观察、覆盖与 usage |
| build_video_index / search_video | 视频与采样配置 → index_id；索引与查询/过滤条件 → 排序帧及时间 |
| detect_objects / track_objects | 图像或视频、类别、阈值等 → 检测或轨迹摘要、产物 |
| read_detection_details / crop_image | 文件及分页 → 检测记录；图像、框及 padding → 裁剪图 |

目标中的 extract_video_clip、video_question_answer、recognize_text 尚无 MCP 注册。

**后续兼容约定。** 保留旧参数、返回字段和相对路径。新增可选 tool_call_id、status(success/partial/error)、error_type、executed、源时间范围、artifact_paths 和可空 usage。部分成功需提供有效观察及缺项；传输中断后执行结果不明标记 unknown。有副作用且结果未知的调用不得无依据重放。旧调用由适配器读入，原始记录保留。

EvidenceRecord 沿用架构 §8.2：evidence_id、video_id、源时间 start_seconds/end_seconds、source_tool、artifact_paths、observation、verification_status、related_task_ids、provenance、created_at。provenance 包含调用 ID、工具/模型版本、采样与关联证据。检索结果先记 candidate，经核实可记 observed；歧义记 uncertain，局部排除记 rejected 并保留范围与密度。冲突保留各自来源，未知时间显式为空。

## 4. 实测、Trace 与状态

本轮在本机执行以下离线回归，12/12 通过，用时 10.700 秒。覆盖源时间窗口、真实 MCP Schema、mock 探索调度、usage、评分器及实际 stdio 断线重连。恢复后读取 test.mp4 得到 10 秒，清理后子进程为零。[原始运行日志](phase0/offline-tests.log)

```sh
/root/miniconda3/envs/videoagent/bin/python -m unittest -v tests.test_video_overview tests.test_resource_tracker tests.test_eval_scoring_regression tests.test_mcp_manager_fault_injection
```

tests/ 另有采样与帧交接、规划、检索、专家模型、评估有效性、健康检查/SSE、运行队列及崩溃恢复测试。evaluation/ 含数据集、评分、Trace adapter、配置、消融和历史 diagnostics；scripts/ 含评估与部署验证入口。真实模型、服务或权重依赖的用例未纳入上述通过数。

| 历史任务 | 运行状态与延迟 | 已上报 tokens | 证据质量与故障 |
|---|---|---:|---|
| [Task 6](phase0/task6.json) | completed，77.029 秒 | 11,710 | 回答给出去重下界 5，却把跨帧外观差异当作区分依据；身份链不足，保留为质量失败回归。 |
| [Task 7](phase0/task7.json) | failed，120.009 秒 | 24,117 | 已有多次成功工具调用，随后 TimeoutError，无最终回答。 |

原件位于 outputs/bunny_authorized_jnxZMx/traces，两次运行均注册 10 个工具；当前为 11 个。这些历史结果不代表本轮在线复跑。其他历史批次也有不同终态，例如 outputs/bunny_fixed_1215/release_diag 的 Task 6 遇重连错误，Task 7 返回 completed。

两个归档 Trace 都有 VQA 成功事件，experts.calls 却为 0。models/vlm.analyze 返回 usage；select_panels 仅返回解析内容；Deep invoke_mcp 未将视觉 usage 归集为专家事件。现有汇总中的 model_usage_complete 只覆盖已记录事件。表内数值仅为已上报小计。

运行生命周期包括 queued、running、cancelling、cancelled、completed、failed。Deep run 收到无待执行工具的最终 AIMessage 即记 completed，异常记 failed。工具执行、子任务满足程度、最终回答质量需独立评分；取消需保留 API 与 Trace 各自的终态。

## 5. 固定回归任务与评估协议 v1

只向被测 Agent 提供视频、query 和题目规定的会话历史。人工参考、期望工具、评分说明和标注区间仅供离线评估。

| 固定任务 | 输入与参考 | 评分条件 |
|---|---|---|
| 基本、元数据、计数、复用和隔离 | evaluation/datasets/smoke.jsonl 全部条目，沿用每条原 query、顺序及会话边界。test.mp4 时长 10 秒；traffic.mp4 第 1 秒检测 18 人为模型回归值。 | 精确答案或已有断言；details/reuse 检查读取原产物；独立会话、缺文件和越界保留预期行为。 |
| 单帧属性 | “描述 big_buck_bunny.mp4 第 114 秒的画面，给出可复核图像。” | 基于本地对应源帧人工记录主体、可见属性和歧义。正式视觉参考待签署。 |
| 语义检索与定位 | tests/gt/retrieval_target_human.json 的 Q01–Q08，仅输入原 query 与视频。 | 使用文件内八个人工源时间区间；帧落入标注闭区间即命中，段以 IoU ≥ 0.5 为命中。报 Recall@1、@3、@5。 |
| 全局与因果理解 | “概述 big_buck_bunny.mp4 的开端、转折、结局及因果关系，提供各阶段证据。” | tests/gt/bbb_reference.json 内 E1–E7 按原权重和 0/0.5/1 计分；当前为来源草案，本地版本、时间与身份待人工复核。 |
| 角色去重与短事件 | 归档 Task 6/7 的 query 字段逐字使用，每题新会话。 | Task 6 核对前中后覆盖、同框或连续身份依据及下界；Task 7 核对对象、发射前后画面及源时间。以独立人工观察签署真值；不从历史答案反推。 |
| 故障恢复 | tests/test_mcp_manager_fault_injection.py 断连与清理；tests/test_run_crash_recovery.py 原用例。 | 检查重连代际、后续元信息、未知操作重复执行次数、清理与会话连续性。本轮仅前一文件实跑。 |

**控制变量。** 固定视频 SHA、模型、参数、硬件、工具集合、预算及执行入口。线上方案每题独立重复三次，跨轮题共用同一 thread；列明可控种子和服务端不可控随机性。冷态使用独立空索引目录，热态复用同配置索引，两组分别报告。按阶段选择 B0 原生视频、B1 均匀采样、B2 RAG、B3 ReAct、B4 Deep Agents 或 Full，对未实现方案标 N/A。

**任务与证据。** 全部提交计入分母，分别报告完整、部分、失败和取消数；完整通过需满足全部强制子项。证据正确率按需要证据的断言计，源帧可回读且支持断言才计正确；缺证为未支持。时间段报告交集时长/并集时长；缺人工区间记 N/A。报告每次原值、各题结果及组内中位数。确定性元信息、隔离、错误处理和接口回归须全部通过，非幂等操作重复副作用须为零。视觉收益和成本阈值仍缺重复样本支持，先标探索性；正式对照前签署阈值。

**资源。** 按实际模型请求去重，Controller/VLM 分别统计输入、输出；视觉和缓存 tokens 属输入子集，Embedding 单列。记录已知小计、已上报/应计调用数，缺失记 unknown。费用按模型及价目版本或账单核对；记录采样帧数、重试及预算违规。端到端 wall time 单独计量，并分别报告排队、建库及工具延迟。

## 6. 人工验收事项

1. 确认规则文件名与基线身份，审阅工作树差异和现有测试证据。
2. 独立复核本地视频，在评估侧记录视频哈希、答案、源起止秒、证据帧、歧义、标注人和日期。待签署项为单帧属性、全局叙事及 Task 6/7；八条已有检索区间不能代替这些真值。
3. 确认评估协议、历史失败与缺失指标，决定是否接受本基线。Phase 1 尚待明确批准。
