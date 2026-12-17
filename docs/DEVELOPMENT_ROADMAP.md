# VideoAgent v2.0 — Development Roadmap

> 当前阶段：Phase 4（技术建议 LIMITED-GO，待人工验收）  
> 架构依据：`docs/ARCHITECTURE.md`  
> 开发约束：`AGENTS.md`  
> 状态说明：Phase 2 技术建议 LIMITED-GO。Phase 3 技术建议 LIMITED-GO；用户已批准执行 Phase 4。

## 1. 开发纪律

- 一次只实施一个阶段；未经用户确认不得自动进入下一阶段。
- 每阶段先审计相关代码、明确修改范围，再实施、测试和验收。
- 已有功能优先复用；不为匹配目标目录而进行无收益重构。
- 不针对 Big Buck Bunny 或特定测试问题硬编码规则、答案或时间戳。
- 发现跨阶段问题时记录到 Backlog；仅允许为当前阶段验收所必需的最小前置依赖，记录理由和影响。
- 每阶段保存配置、测试命令、结果、Trace、已知限制与验收结论。
- 阶段通过不等于所有研究假设成立；效果不佳的方案允许 NO-GO，并保留可工作的回退路径。

## 2. 总体进度

| 阶段 | 目标 | 依赖 | 状态 |
|---|---|---|---|
| Phase 0 | Architecture Freeze & Audit | 无 | ACCEPTED |
| Phase 1 | Video Understanding Foundation | P0 | ACCEPTED (LIMITED-GO) |
| Phase 2 | Multimodal Video RAG | P1 | AWAITING ACCEPTANCE |
| Phase 3 | Adaptive Video Exploration | P2 | AWAITING ACCEPTANCE |
| Phase 4 | Memory & Context Engineering | P3 | AWAITING ACCEPTANCE |
| Phase 5 | Long-horizon Task Execution | P4 | NOT STARTED |
| Phase 6 | Resource-aware Execution | P5 | NOT STARTED |
| Phase 7 | System Integration & Evaluation | P6 | NOT STARTED |

现有 Deep Agents、MCP、视觉专家和部署功能在各阶段持续保留。Phase 5 是长任务能力的系统验收阶段，而不是首次启用规划。

## 3. Phase 0 — Architecture Freeze & Audit

### Objective
冻结目标架构，建立真实代码基线、回归任务和可比较的评估口径。

### Implementation Tasks
- [x] 确认 AGENTS.md、ARCHITECTURE.md 与本路线图一致。
- [x] 审计当前 Git 版本、目录、依赖、工具 Schema、Deep Agents 配置、Memory 与部署入口。
- [x] 建立现有文件到目标模块的映射，区分已实现、部分实现、未实现及废弃能力。
- [x] 保存当前代码版本与配置；保留现有测试及 Task 6/7 Trace。
- [ ] 定义固定回归任务、人工参考答案及时间证据标注；标注独立于 Agent 输入。
- [x] 明确 token、延迟、任务状态和证据正确性的统计口径；记录缺失指标。
- [x] 定义后续工具结果与 EvidenceRecord 的最小兼容契约。

### Out of Scope
不重构业务模块，不替换框架，不调整采样算法或剧情 Prompt。

### Acceptance Criteria
实际代码清单、架构差距、基线配置、回归测试结果及指标定义均有记录；已知失败被保留而非隐藏；用户确认架构基线。

### Deliverables
Architecture audit、baseline manifest、回归测试清单、基线 Trace、最小接口契约。

### Phase 0 验收记录 · 2026-12-16

- 基线为 master 的 13c1eec38c94c2c60554b02706b1df1310cf9077 加归档的工作树差异及新增文件。[详细审计与评估协议](ARCHITECTURE_AUDIT.md)
- 本轮交付为审计报告、基线附件及本路线图。12 项离线回归通过，保留 Task 6 身份证据不足和 Task 7 超时两份原始 Trace。未修改运行接口。
- 已知问题包括评估器仍走旧 Agent、历史 VQA 签名与当前不同、关键词触发固定探索、VLM usage 未计入任务总量。
- 规则文件名已统一为 AGENTS.md；固定题目和八个人工检索区间已记录，其他视觉参考和时间证据待独立人工签署。
- 用户已确认 AGENTS.md 更名并明确批准进入 Phase 1。保留历史基线与尚待人工签署的标注。

## 4. Phase 1 — Video Understanding Foundation

### Objective
建立可靠、独立、可复用的视觉理解能力，确认原生视频输入的实际效果与限制。

### Implementation Tasks
- [x] 核实当前 Qwen3-VL API 支持的视频输入形式、时长、大小、采样与 usage 限制。
- [x] 实现或验证 extract_video_clip 与独立 video_question_answer；保留兼容回退。
- [x] 将 visual_question_answer 收敛为单图/多图理解，迁移隐藏式全局检索职责；保证原有入口可兼容或明确迁移。
- [x] 统一图像缩放、视觉输入预算及源时间戳映射。
- [x] 接入最小证据记录、Artifact 引用、LLM/VLM usage 与调用耗时统计。
- [x] 对比 Contact Sheet、Multi-frame QA、Native Video QA，覆盖属性、动作、时序和全局理解任务。

### Out of Scope
不替换 Controller，不重构检索算法，不实现完整分层记忆或成本路由，不添加视频专用规则。

### Acceptance Criteria
接口和时间戳映射测试通过；原有图像理解回归通过；明确原生视频支持范围及失败回退；对比实验记录答案质量、证据正确性、延迟和视觉成本。Native Video QA 若不可用或收益不足，记录 LIMITED-GO/NO-GO 并确认替代方案，不伪造成功。

### Deliverables
视频 QA 工具、统一视觉输入配置、测试、对比报告及 Trace。

### Phase 1 验收记录 · 2026-12-16

新增两个 MCP 工具、统一视觉尺寸预算、补充 Trace 的视觉 usage 与证据引用。13 项本地回归通过，现有双帧 QA 在线返回，两种图像输入和原生视频各完成三轮。短片连续视频可用，精细时间定位和长片泛化未经验证。用户已确认 LIMITED-GO 并批准进入 Phase 2。[实验报告与 Trace](phase1/REPORT.md)

## 5. Phase 2 — Multimodal Video RAG

### Objective
建立可复用的视觉与文本索引，提高候选检索可靠性。

### Implementation Tasks
- [x] 审计并复用现有 CLIP + FAISS、采样和缓存实现。
- [x] 实现通用视频分段及带时间范围的 Segment Caption。
- [x] 建立 Caption Embedding + FAISS 索引，保留来源与覆盖信息。按本阶段批准范围，BM25 为可选；已有工具 Schema BM25 未接入视频检索。
- [x] 实现视觉/文本 Hybrid Retrieval、候选去重及时间范围返回。
- [x] 完善索引持久化、缓存命中、版本失效及不同视频隔离。
- [x] 对比视觉检索、文本检索、联合检索及现有 Contact Sheet 定位。

### Out of Scope
不实现完整自适应搜索树，不重写 Agent，不建立完整 Object Re-ID 系统。

### Acceptance Criteria
索引覆盖与时间戳正确；重复查询可复用缓存；修改视频或配置后正确失效；候选与观察状态明确区分；在固定标注集报告 Recall@K、候选正确性、冷/热延迟及建库成本。联合检索无收益时保留最佳已验证方案并记录原因。

### Deliverables
多模态索引、search_video 接口、缓存测试、检索消融报告。

### Phase 2 执行记录

已交付独立视觉、文本和 RRF 三路候选检索。合成片三路实验与现有 Contact Sheet 补充诊断完成，25 项最终回归通过；真实帧级与片段 MCP 已验证。BBB 已从 300 帧视觉索引和 6 条成功描述恢复，64 段建库完成，八条固定查询均完成三路对照。首次冷建成本不完整，续建与热缓存已分报。技术建议 LIMITED-GO，待人工验收。[报告](phase2/REPORT.md) · [冻结协议](phase2/protocol.md)

## 6. Phase 3 — Adaptive Video Exploration

### Objective
实现通用粗到细探索，避免在错误候选区域持续投入资源。

### Implementation Tasks
- [x] 建立 Global / Segment / Local / Evidence 多粒度观察能力。
- [x] 支持多个候选时间段及低成本候选验证。
- [x] 支持根据验证结果局部补采、连续片段 QA 或切换候选。
- [x] 记录已探索区间、采样密度、失败假设及未解决证据；允许有依据的重访。
- [x] 提供有界采样参数、调用次数限制与可配置的停止条件。
- [x] 比较固定采样、现有补采策略与粗到细探索。

### Out of Scope
不实现针对角色或弹弓等具体事件的专用工作流，不训练新模型，不引入完整 RL 或复杂多 Agent 架构。

### Acceptance Criteria
多候选、错误候选、短时事件、全局覆盖等测试通过；记录定位 Recall、Temporal IoU（适用时）、采样帧数、VLM 成本和任务正确率；验证失败后具备切换方向能力；不得把稀疏负证据视为整段不存在目标。收益不足时记录限制并保留回退。

### Deliverables
探索模块、候选验证机制、探索记录、消融实验。

## 7. Phase 4 — Memory & Context Engineering

实现、回放对照、失败案例及验收范围见[技术报告](phase4/REPORT.md)和[接口说明](phase4/INTERFACES.md)。

### Objective
实现跨任务证据复用、分层记忆和长上下文管理。

### Implementation Tasks
- [ ] 将已有 Artifact、索引和观察记录整合为 Global / Segment / Evidence Memory。
- [ ] 完善 Evidence Store、来源追踪、冲突证据与状态更新。
- [ ] 整合 Deep Agents 原生 Todos/State，保留用户目标、进度、未解决问题和证据引用。
- [ ] 复用原生摘要及文件卸载能力，实现按需上下文选择，避免双重压缩。
- [ ] 完善 Session Memory、Checkpoint、持久化和视频隔离。
- [ ] 验证跨任务复用、跨会话隔离、压缩后证据可回读及恢复能力。

### Out of Scope
不重新实现 Deep Agents 规划器，不训练记忆模型，不要求实现通用跨镜头 Re-ID。

### Acceptance Criteria
原始目标、Todos、证据引用及未解决要求在压缩后完整保留；不同视频和会话无串扰；Artifact 可追溯；历史证据可复用且不必要的视觉调用减少；记录上下文 tokens、回答质量、复用率和恢复测试结果。

### Deliverables
Memory Schema、持久化实现、Context Engineering、压缩与复用评估报告。

## 8. Phase 5 — Long-horizon Task Execution

### Objective
在稳定的视频能力与记忆基础上验证 Deep Agents 的复杂长任务执行能力。

### Implementation Tasks
- [ ] 验证简单任务直接执行与复杂任务原生 Todos 规划。
- [ ] 验证多步骤任务进度、证据缺失、工具失败后的重规划。
- [ ] 验证任务中断、MCP 重连、Checkpoint 恢复及有限重试。
- [ ] 测试几十次工具调用或多轮上下文压缩后的目标保持能力（通过合适任务或受控压力测试，不强制无意义调用）。
- [ ] 建立同模型、同工具、同预算的 ReAct 与 Deep Agents 对照实验。

### Out of Scope
不发明新的 Agent 框架，不因单个测试失败替换 Controller，不添加针对特定剧情的规划模板。

### Acceptance Criteria
复杂任务能追踪子任务与总目标；失败可重规划或明确部分完成；恢复不丢失关键状态；记录任务成功率、证据正确率、重复调用、延迟及成本。若 Deep Agents 无稳定收益，记录适用边界并提交评审，不擅自替换架构。

### Deliverables
长任务测试集、恢复测试、ReAct/Deep Agents 对照报告。

## 9. Phase 6 — Resource-aware Execution

### Objective
在保证任务质量的前提下实现资源预算管理和成本感知工具选择。

### Implementation Tasks
- [ ] 完善 Controller、VLM、Embedding、专家工具的统一成本统计；校验累计口径。
- [ ] 建立任务级 Budget Manager 与软截止时间，预留最终回答资源。
- [ ] 建立 Tool Capability Profile 与基于实测的 Tool Cost Profile。
- [ ] 实现可解释的 Cost-aware Tool Routing；支持配置与回退。
- [ ] 实现预算不足时的部分回答、取消及资源释放。
- [ ] 在不同预算下比较默认路由、成本感知路由的质量—成本关系。

### Out of Scope
不引入未经验证的 RL Router，不通过降低答案质量或隐藏失败制造成本收益。

### Acceptance Criteria
预算检查、超时降级、取消、有限重试测试通过；未知 usage 不记为零；视觉 tokens 不重复累计；报告任务质量、延迟、API cost、调用次数及预算违规情况。若成本优化没有可靠收益，保留默认路由。

### Deliverables
Budget Manager、Cost Tracker、Tool Profiles、预算约束与路由评估报告。

## 10. Phase 7 — System Integration & Evaluation

### Objective
完成可部署、可复现、可展示的完整 Agent 工程系统。

### Implementation Tasks
- [ ] 完善 FastAPI、SSE、CLI 与 Web UI 的统一执行入口。
- [ ] 验证流式任务状态、证据展示、取消、错误及部分回答。
- [ ] 完成 Docker 构建、部署、环境配置和启动文档。
- [ ] 执行完整回归测试与公开 Benchmark 子集评估。
- [ ] 整理架构图、API 文档、演示案例、实验结果和可核实的简历指标。

### Out of Scope
不在交付阶段无依据增加新模块或改写核心架构，不宣称未测试的性能收益。

### Acceptance Criteria
可按文档复现启动；CLI/Web 业务行为一致；核心回归、故障恢复和部署测试通过；公开样本与自建任务结果可追溯；报告真实局限及未完成能力。

### Deliverables
部署配置、完整测试报告、Benchmark 结果、演示与项目文档。

## 11. 统一评估协议

### 11.1 任务与指标

| 类别 | 主要指标 |
|---|---|
| Basic Tool Use | 正确率、延迟、工具成功率 |
| Visual Understanding | 答案正确率、视觉证据正确率 |
| Video Retrieval | Recall@K、时间定位误差、Temporal IoU（有区间标注时） |
| Long-horizon Execution | 任务完成率、部分完成率、重复调用、恢复成功率 |
| Context Engineering | 输入 tokens、证据保留、复用率、答案质量 |
| Resource Efficiency | 延迟、LLM/VLM tokens、API cost、预算违规 |

### 11.2 固定对照方案

B0 Direct Native Video QA；B1 Uniform Sampling + VQA；B2 Video RAG + VQA；B3 ReAct + MCP；B4 Deep Agents + MCP；Full 完整 v2.0。

不要求每阶段运行全部基线，只运行与本阶段假设有关的对照。固定模型、数据、工具能力、预算和缓存条件，记录随机性及重复次数。Phase 0 在查看新方案结果前确定任务集和定量验收阈值；若缺乏合理阈值，先做探索性实验，再冻结正式验收协议。不得事后挑选有利样本。

### 11.3 回归任务来源

保留现有 traffic、test、Big Buck Bunny 任务（以实际仓库审计为准），逐步加入 Video-MME、MLVU、NExT-QA 代表性样本。Task 6 角色去重与 Task 7 弹弓事件作为已知失败回归项，不能作为唯一验收依据。人工参考答案与时间证据独立保存，不注入 Agent Prompt 或索引。

## 12. 阶段验收记录模板

每阶段结束后追加一条记录并更新第 2 节状态。

```markdown
### Phase X — Acceptance Record
- Date:
- Git commit / configuration:
- Scope implemented:
- Files changed:
- Interface changes and migration:
- Test commands and results:
- Baseline vs. new results:
- Evidence / trace paths:
- Known limitations:
- Deferred issues:
- Decision: GO / LIMITED-GO / NO-GO
- User approval to proceed: Pending
```

状态定义：NOT STARTED、IN PROGRESS、BLOCKED、AWAITING ACCEPTANCE、ACCEPTED。GO 表示满足已冻结验收标准；LIMITED-GO 表示仅批准限定范围；NO-GO 表示不接受当前方案。后两种决策须明确后续处理或回退方式。只有用户批准后才能进入下一阶段。

## 13. Initial Backlog

| 问题 | 归属阶段 |
|---|---|
| 工作树已审计；规则文件名、独立标注与基线确认待验收 | P0 |
| 原生视频 API 能力待确认 | P1 |
| 同样八帧 VQA 的视觉 tokens 差异过大 | P1 |
| Contact Sheet 候选描述与单帧观察冲突 | P2 |
| 错误候选区域重复搜索 | P3 |
| 跨帧身份歧义被错误升级为确定结论 | P3/P4：证据验证与不确定性管理 |
| 长任务进度及失败重规划待系统验证 | P5 |
| 任务总 tokens 与 VLM usage 统计不一致 | P0 定义口径、P1 基础采集、P6 完整校验 |
| 硬超时导致无最终回答 | P6（必要的基础保护可提前，经记录批准） |

## 14. 当前行动

Phase 3 技术建议 LIMITED-GO。已完成有界探索、本地诊断、接口回归及 90 个 Qwen3-VL 正式组合。E2 保留为可选策略，BBB 时间定位仍不可靠。等待人工验收。[Phase 3 报告](phase3/REPORT.md)
