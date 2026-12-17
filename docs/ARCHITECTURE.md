# VideoAgent v2.0 — Architecture Specification

> 状态：待确认的架构基线（Architecture Baseline）  
> 适用范围：VideoAgent v2.0 及后续增量开发  
> 配套文档：`AGENTS.md`、`docs/DEVELOPMENT_ROADMAP.md`

## 1. 项目定位

Resource-aware Multimodal Video Agent：面向开放式视频理解任务，基于成熟 Agent 框架、多模态检索、视觉专家工具和分层记忆，实现自然语言驱动的视频分析、复杂长任务执行、多轮交互及资源感知执行。

项目属于 Agent 工程开发，不以提出新的 Agent 算法或训练新的视频理解模型为目标。Big Buck Bunny 是回归测试视频，不是业务设计规范。

### 1.1 核心技术主线

1. Agent Orchestration：自主规划、工具协同、任务进度管理与恢复。
2. Agentic Video RAG：多模态检索、粗到细探索、视觉证据验证。
3. Hierarchical Memory & Context Engineering：分层记忆、结构化任务状态、按需上下文注入与压缩。
4. Resource-aware Execution：成本统计、预算约束和工具选择。

### 1.2 非目标

- 不自行训练通用视频理解模型或重新发明 Agent 框架。
- 不针对单一视频、角色、剧情或测试问题编写特殊业务逻辑。
- 不为了增加技术名词而引入无实际收益的模块。
- 不进行无必要的全仓库重写或框架替换。

## 2. 技术选型

| 模块 | 技术路线 |
|---|---|
| Controller | LangChain Deep Agents；Qwen 系列 LLM |
| Planning | Deep Agents 原生 Todos、状态管理与规划能力 |
| Tool Integration | MCP；默认静态工具绑定，动态检索作为可选优化 |
| Visual Understanding | Qwen3-VL；Image QA、Multi-frame QA、Native Video QA |
| Video RAG | CLIP、文本 Embedding、BM25、FAISS |
| Exploration | Query-aware Coarse-to-Fine Exploration |
| Vision Experts | YOLO、ByteTrack、OCR（按需扩展） |
| Memory | Global / Segment / Evidence；Task / Session State |
| Context | Selection、Summarization、Artifact Offloading |
| Persistence | SQLite、FAISS、文件 Artifact |
| Application | FastAPI、SSE、Web UI、CLI |
| Deployment | Docker、PyTorch、OpenCV、FFmpeg |

具体模型版本、API 参数和采样预算通过配置管理，不作为永久固定的算法常数。原生视频 API 能力必须通过实际测试确认。

## 3. 总体架构

```mermaid
flowchart TD
    APP[Application: Web / CLI / FastAPI / SSE] --> AG[Deep Agents Controller]
    AG --> MCP[MCP Tool Interface]
    MCP --> VQA[Visual Understanding]
    MCP --> RAG[Video RAG]
    MCP --> EXP[Video Exploration Primitives]
    MCP --> VE[Vision Experts]
    AG <--> MEM[Memory Services]
    AG <--> CTX[Context Engineering]
    CTX --> MEM
    AG <--> RT[Runtime and Resource Management]
    MCP --> RT
    VQA --> MEM
    RAG --> MEM
    EXP --> MEM
    VE --> MEM
    VQA --> INF[Models / Storage / Video Processing]
    RAG --> INF
    EXP --> INF
    VE --> INF
    MEM --> INF
```

Memory 与 Runtime 是横向公共服务，不是固定的串行处理阶段。Controller 决定任务级探索顺序；业务模块实现有界、可测试的算法操作。

## 4. Application Layer

提供 CLI、Web UI、FastAPI 和 SSE。负责请求解析、会话标识、任务提交、流式状态与结果展示、取消请求。不得包含任务规划或视觉处理算法。CLI 与 Web 使用相同的 Agent 执行入口。

## 5. Agent Orchestration Layer

固定使用 Deep Agents，优先复用原生规划、Todos、状态、文件卸载和上下文管理机制。简单任务直接调用工具，复杂任务按需规划，不强制每个请求生成计划。

执行闭环：理解目标 → 规划或更新 Todos → 执行子任务 → 记录观察与证据 → 检查进度及预算 → 继续、重规划或结束。

Controller 必须区分工具成功、子任务完成、用户任务完成。它负责选择工具、综合证据和回答，不负责抽帧、特征计算、跟踪或图像编码。检索失败后应考虑其他候选区域或检索方式，而非无条件重复同一操作。保留未解决问题及已探索区域；不强制针对某类问题编写固定工作流。

## 6. Video Intelligence Layer

### 6.1 Visual Understanding

| 能力 | 输入 | 输出 |
|---|---|---|
| Image QA | 单张图片、问题 | 带来源的视觉观察 |
| Multi-frame QA | 图片序列、时间戳、问题 | 逐帧及跨帧观察 |
| Native Video QA | 视频或连续片段、问题、预算 | 时序观察及证据引用 |

统一视觉输入预算与实际 usage 统计。Native Video QA 优先用于需要连续时序的任务，但其准确率和成本必须通过基线验证。若 API 不支持所需视频输入，明确记录限制，使用有时间戳的多帧方案作为回退，不伪装成原生视频理解。

VQA 不负责隐藏式全局检索、任务规划和无限补帧。时间戳必须区分源视频时间与片段相对时间；模型无法提供精确定位时标记不确定。

### 6.2 Multimodal Video RAG

- Visual Index：对采样帧或片段提取 CLIP 特征并建立 FAISS 索引。
- Text Index：生成带时间范围和来源的片段描述，建立文本 Embedding 与 BM25 索引。
- Hybrid Retrieval：融合视觉与文本候选，排序、去重并保留不同时间区域的候选。
- 持久化索引：按视频身份、采样配置、模型版本和索引版本管理缓存；视频或配置变化时正确失效。

片段描述可以按需生成并逐步完善，不要求所有视频首次查询时完整文本化。全局摘要、Caption 和检索结果均可能不准确，不得直接升级为已验证事实。

### 6.3 Video Exploration

采用粗到细的四级探索：

| 粒度 | 职责 |
|---|---|
| Global | 全局覆盖与初步内容认知 |
| Segment | 根据 Query 检索多个候选时间段 |
| Local | 对相关候选进行局部补采或细化 |
| Evidence | 获取精细图像或连续片段并验证 |

先低成本检查候选，再对可信区域投入更多预算；根据验证结果更新候选优先级。保留探索记录，允许有理由的重新访问。全局计数、总结等任务需要考虑时间覆盖，不能只依赖 Top-K 相似度。短时事件需要连续时序证据。Contact Sheet 保留为辅助预览方式，而非唯一检索入口。

采样、分段、候选排序属于业务模块；是否继续探索、切换候选或结束由 Controller 在预算约束下决定。不得硬编码剧情时间点。

### 6.4 Vision Experts

保留 YOLO、ByteTrack、OpenCV 等现有能力，OCR 按实际需求扩展。专家工具承担明确的检测、计数、跟踪和处理任务；VLM 承担开放式语义理解。ByteTrack 的轨迹 ID 不等于跨镜头全局实体身份；通用检测器不保证识别动画角色。跨帧实体关联必须保留不确定性。

## 7. MCP Tool Interface

目标工具集合如下；Phase 0 审计实际接口，按路线图增量迁移。

| 类别 | 工具 | 职责 |
|---|---|---|
| Access | get_video_info | 视频元信息 |
| Access | extract_frames | 区间采样 |
| Access | extract_frame_at_timestamp | 精确抽帧 |
| Access | extract_video_clip | 连续视频裁剪 |
| Understanding | visual_question_answer | 单图或多图理解 |
| Understanding | video_question_answer | 原生视频理解 |
| Retrieval | build_video_index | 构建或更新视频索引 |
| Retrieval | search_video | 检索候选帧或片段 |
| Experts | detect_objects | 检测 |
| Experts | track_objects | 跟踪 |
| Experts | read_detection_details | 读取检测产物 |
| Processing | crop_image | 区域裁剪 |
| Processing | recognize_text | OCR，可选 |

工具契约：明确输入、输出、时间范围、Artifact 引用、状态、错误类型及 usage。区分 success、partial、error；传输异常与业务异常分别处理。大结果外部存储，返回摘要及引用。已有接口优先兼容，必要变更需记录迁移方案。工具调用成功不代表观察内容正确。

默认静态绑定；动态工具发现作为可选实验，不作为长视频理解的前置条件。

## 8. Memory & Context Layer

### 8.1 Hierarchical Video Memory

| 层级 | 内容 |
|---|---|
| L1 Global Memory | 元信息、全局摘要、覆盖范围 |
| L2 Segment Memory | 时间段描述、索引、局部摘要 |
| L3 Evidence Memory | 原始帧、片段、视觉观察、检测结果、来源 |

持久化、按 video_id 隔离、跨任务复用。摘要指向底层证据；更新证据时关联摘要应可失效或修订。记忆不等于 LLM 上下文。

### 8.2 Evidence Store

逻辑数据契约（不是要求重新实现一套数据库）：

```yaml
EvidenceRecord:
  evidence_id: string
  video_id: string
  start_seconds: number
  end_seconds: number
  source_tool: string
  artifact_paths: list[string]
  observation: string
  verification_status: candidate | observed | uncertain | rejected
  related_task_ids: list[string]
  provenance: object
  created_at: timestamp
```

provenance 至少记录来源模型或工具版本、调用标识、采样信息及关联证据。candidate 是检索线索；observed 是经过视觉观察的信息而非绝对真值；uncertain 表示歧义；rejected 表示某候选假设被已有证据否定。排除结论必须限定观察范围，不能从少量负样本推断整段视频不存在目标。冲突证据保留来源，不静默覆盖。

### 8.3 Task Memory

优先扩展 Deep Agents 原生状态而非重复建立规划器。逻辑字段包括 task_id、user_query、video_id、plan/todos、findings、unresolved_questions、evidence_ids、explored_intervals、resource_usage、status。原始目标不可被历史摘要替代；探索记录包括区间、采样密度、查询和验证结果。

### 8.4 Session Memory

管理会话、当前视频、历史问题与回答、任务引用和 Checkpoint。视频记忆与会话状态分离。持久化优先复用已有 Checkpointer，按需迁移 SQLite；验证恢复后不会串视频、重复执行有副作用的操作或丢失任务目标。

### 8.5 Context Engineering

| 信息 | 策略 |
|---|---|
| System / 当前用户目标 | 完整保留 |
| 当前计划与未解决问题 | 结构化保留 |
| 相关证据 | 按需检索、保留引用与不确定性 |
| 最近工具结果 | 保留必要细节 |
| 历史消息 | 摘要压缩 |
| 大型工具输出 | Artifact Offloading |
| 原始图像和视频 | 外部存储、按需加载 |
| 已排除候选 | 简要记录及适用范围 |

优先复用 Deep Agents 原生压缩与卸载机制，避免双重摘要。压缩上下文不等于删除记忆。通过任务状态和证据引用验证压缩前后关键信息完整性。

## 9. Runtime & Resource Management

### 9.1 Budget Management

任务级预算包含 wall time、LLM calls、tool calls、文本 tokens、视觉 tokens、采样帧数及 API cost。昂贵调用前检查剩余预算；使用软截止时间预留最终回答资源。硬超时负责最终保护，不能作为正常结束策略。预算不足时返回已有证据、未完成要求和 partial 状态。

### 9.2 Cost-aware Tool Routing

建立 Tool Capability Profile 与 Tool Cost Profile。优先考虑已有证据复用及适合任务的低成本工具，必要时升级至高成本视觉理解。工具选择必须同时考虑能力、证据质量与成本，不单纯选择最便宜的工具。先测量真实成本，再引入规则化或模型辅助路由；不将 RL 作为当前必要依赖。

### 9.3 Reliability

保留 MCP 自动重连、传输与业务错误区分、有限重试。支持工具超时、取消、Artifact 完整性校验及 Checkpoint 恢复。重试需遵守预算，避免重复产生不可逆副作用。

### 9.4 Observability

每个任务记录 task_id、工具调用链、模型版本、参数、证据引用、计划变化、延迟、错误与资源消耗。分别记录 Controller LLM 与 VLM 的输入/输出 tokens，视觉 tokens 若为输入 tokens 子集不得重复相加。未知 usage 标为 unknown，不用零代替。区分冷启动与热缓存、任务状态与答案质量。

## 10. 统一任务执行流程

1. 解析用户请求、视频身份与会话。
2. 加载相关记忆及预算。
3. Deep Agents 按复杂度决定直接执行或规划。
4. 判断已有证据是否满足任务；否则检索、探索、观察或调用专家。
5. 更新证据、任务状态与资源记录。
6. 检查目标完成度、未解决问题和剩余预算，必要时重规划。
7. 输出回答、必要的时间戳与证据引用、未确认事项及任务状态。

不同任务可跳过不需要的阶段。元信息查询不必调用 VLM；动作理解可检索后调用连续片段 QA；全局总结可使用分段记忆。以上为通用能力组合，不是按问题关键词硬编码的流程。

## 11. 目标逻辑目录

```text
VideoAgent/
  agents/                 # Controller, prompts, state, middleware
  video_intelligence/
    understanding/        # Image QA, Video QA
    retrieval/            # Visual/text index, hybrid retrieval
    exploration/          # Sampling, segmentation, refinement
    experts/              # Detection, tracking, OCR
  memory/                 # Video, evidence, task, session memory
  context/                # Selection, compression, artifact management
  runtime/                # Budget, usage, execution, tracing
  mcp_servers/            # MCP business tool adapters
  clients/                # LLM, VLM, MCP connection clients
  api/                    # FastAPI and SSE
  frontend/
  evaluation/
  tests/
  data/
  outputs/
  configs/
  docs/
    ARCHITECTURE.md
    DEVELOPMENT_ROADMAP.md
  AGENTS.md
```

这是逻辑归属，不是立即移动文件的要求。Phase 0 建立现有文件到目标模块的映射，避免无收益重构。业务工具不得反向依赖 Controller；Memory 不负责规划；Runtime 不包含具体视频剧情逻辑。

## 12. 评估原则

固定回归任务覆盖元信息、视觉属性、检测计数、语义检索、时序定位、全局理解、复杂长任务、多轮复用、故障恢复。Big Buck Bunny 仅作为其中一个固定样本，逐步引入 Video-MME、MLVU、NExT-QA 的代表性样本。

对比 Direct Native Video QA、Uniform Sampling + VQA、Video RAG + VQA、ReAct + MCP、Deep Agents + MCP 与完整系统。按实验目的控制模型、工具、预算和缓存条件。记录准确率、Recall@K、Temporal IoU（有区间标注时）、任务完成率、证据正确性、延迟及成本。不能用工具成功率替代答案正确率。

## 13. 技术参考

- Deep Agents：<https://docs.langchain.com/oss/python/deepagents/overview>
- Qwen3-VL：<https://github.com/QwenLM/Qwen3-VL>
- VideoAgent: Long-form Video Understanding with Large Language Model as Agent：<https://arxiv.org/abs/2403.10517>
- VideoAgent: A Memory-augmented Multimodal Agent for Video Understanding：<https://arxiv.org/abs/2403.11481>
- DrVideo：<https://github.com/Upper9527/DrVideo>
- VideoTree、VCA：查询感知层次化探索与搜索思想。
- VideoARM：<https://arxiv.org/abs/2512.12360>，按需观察与层次化记忆参考。

上述为设计参考，不宣称本项目已复现其论文算法或达到其指标。具体实现、依赖与许可证在引入源码前审查。

## 14. 架构变更控制

本文件经用户确认后作为唯一总体架构基线。后续开发必须遵循 AGENTS.md 与 DEVELOPMENT_ROADMAP.md。模块内部实现可在当前阶段范围内优化；跨层职责、核心框架、公共接口或总体技术路线变更需提交原因、实验依据、替代方案、影响与迁移计划，经用户明确批准后实施。测试失败先定位责任模块，不以修改整个架构作为默认解决方式。
