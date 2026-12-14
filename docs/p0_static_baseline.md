# P0.1 静态工具绑定验收

## 路径与配置

默认 `TOOL_BINDING_MODE=static`。开放式任务解析视频后直接使用本次连接授权的工具注册表。常规 Controller 轮绑定完整业务 schema，另有可选的本地计划工具。直接元信息查询走同一执行器或复用当前视频的有效 VideoRecord，不调用模型。静态路径不构造 ToolRetriever，不提供 tool_search、load_tools 或自动 schema 加载。实验入口可显式设置 `TOOL_BINDING_MODE=dynamic`。MCP 连接恢复、CLIP/FAISS 检索及既有采样策略继续使用原有实现。

## 本阶段涉及的文件

| 文件 | 职责 |
|---|---|
| .env.example、evaluation/live.py | 默认模式与历史消融实验的显式模式选择 |
| agent/dynamic_tool_agent.py | 从实际注册表绑定 schema、执行与缓存分流、恢复等待目标、终止状态 |
| agent/task_control.py、agent/tool_state.py、agent/observation_cache.py | 延续 P0 的输入解析、会话状态和带资源版本的缓存 |
| tests/test_static_control.py | 图级验证缓存、重复请求、状态、恢复和调用计数 |
| tests/test_task_planning.py、tests/test_subtask_plan.py、tests/test_tool_disclosure.py | 验证新的终止语义，动态实验显式选择 dynamic |
| scripts/p0_evaluate.py | 真实 stdio 验收入口，P0_EVAL_DIR 隔离输出 |

## 统计口径

逐轮事件在 `outputs/p0_static/traces`，真实工具返回与视觉观察在 `baseline.log` 和 `remaining.log`。Controller 总 tokens 为其输入加输出，VLM 单列。绑定数仅计模型实际绑定的业务工具，Direct 为 0。MCP 执行按工具事件 executed=true 计，控制调用单列。新会话表示 Agent 状态冷启动，磁盘模型和索引可能已热。各时延不含启动 MCP 服务，含图执行和工具调用。真实评估单任务配置 120 秒。静态和可重读的动态轨迹均使用 qwen-plus，视觉调用使用 qwen3-vl-plus；服务端模型快照、硬件负载和提示缓存未锁定。

## 可复核的历史对照

| 任务 | 模式 | 任务质量 | Controller | 已确认 MCP | Controller tokens | VLM tokens | 图内秒数 |
|---|---|---|---:|---:|---:|---:|---:|
| 首次时长 | P0 dynamic + Direct | 634.57 秒 | 0 | 1 | 0 | 0 | 1.291 |
| 首次时长 | P0.1 static + Direct | 634.57 秒 | 0 | 1 | 0 | 0 | 1.304 |
| 热缓存 FPS | P0 dynamic + Direct | 60 fps | 0 | 0 | 0 | 0 | 0.105 |
| 热缓存 FPS | P0.1 static + Direct | 60 fps | 0 | 0 | 0 | 0.186 |
| 第 10 秒画面 | P0 dynamic | 定点抽帧及 VQA，绑定 2 个业务 schema | 3 | 2 | 10,200 | 2,539 | 22.795 |
| 第 10 秒画面 | P0.1 static | 定点抽帧及 VQA，绑定 10 个业务 schema | 3 | 2 | 16,671 | 2,592 | 28.705 |

以上六次均无 Schema Recovery。单次画面描述只支持该帧，关于连续运动的描述仍需更多时间点。此次 static 的 Controller tokens 多 6,471。动态画面查询显式带文件名，静态查询沿用前文；这组观测无法单独估计 schema 数量的因果影响。

更早的用户历史记录中，时长任务失败（11 次 Controller，37,450 tokens，40.246 秒）；角色数没有视觉验证（1 次，3,700 tokens，22.276 秒）；弹弓事件证据不足却标记支持（14 次，114,787 tokens，170.281 秒）。旧记录用 Tool Calls 统计控制及恢复请求，无法从中还原实际 MCP 执行数。跨代比较同时包含 Direct、缓存和 Grounding 的变化。

## 验收期间修复

- 首次静态运行暴露缓存校验函数被执行器局部变量遮蔽的问题。失败 trace 保留在 comparison.csv。
- 原有真实 stdio 集成用例包含“只回答数值和单位”的格式约束，旧入口误走视觉验证。现在独立识别该格式，沿用 Direct 并保留单位要求。修复后 9 项元信息及控制复测通过。
- 角色数初测在 11 个稀疏时间点执行了 VQA，然后错误宣称得到全片总数。该轮质量判定为失败，即使 trace 的状态是 completed。增加轻量范围检查，在非局部计数请求只有采样视觉观察时，交付带证据编号和时间戳的观测，保留全片计数缺口。

## 最终验收（用户实跑 2026-12-14）

归档 `outputs/p0_static/manual_20261214_180444.tar.gz`。两个进程退出码均为 0，4/4 条结果完整。36 项回归全部通过（40.801 秒），含真实 stdio 子进程中断、generation 1→2 后重试及后续调用，清理后没有遗留子进程或待处理任务。四个常规任务均从同一会话绑定全部 10 个授权业务工具，无搜索/加载控制调用，无自动 schema 恢复。输入、输出、VLM tokens 和逐任务调用见同目录 comparison.csv，手动测试行的 trace 路径相对于压缩包。

| 用户实跑任务 | 图状态 | Controller | 确认 MCP 成功执行 | Controller tokens | VLM tokens | 秒 | 答案审查 |
|---|---|---:|---:|---:|---:|---:|---|
| 全片角色数 | partially_completed | 3 | 4 | 24,651 | 25,817 | 69.56 | 列出 12 个时间点的 VQA 观察，明确无法确认总数 |
| 弹弓事件 | budget_exhausted | 3 | 2 | 40,039 | 17,435 | 120.03 | 报告局部观察和未决身份；最后一次工具请求超时，执行结果未知 |
| 5 秒、20 秒画面对比 | completed | 3 | 3 | 35,443 | 4,821 | 43.90 | 交付两个实际截图路径及批量 VQA 对比 |
| traffic.mp4 第 3 秒 | completed | 5 | 3 | 41,048 | 775 | 37.73 | 正确报告时长 2.07 秒、回退至 2.033 秒；末句把单帧结果推广至全片，质量仅部分通过 |

**修复前决策：NO-GO（正式进入 P1）。** 静态绑定、Direct 性能、基本生命周期和恢复回归通过，可保留本版作工程对比基线。角色和弹弓任务的非成功终止符合阶段约定。阻碍正式放行的是第二视频回答把最后一帧的交通元素缺失推广成全片事实。现有稀疏计数保护不能覆盖这种自由文本结论。在通用观察范围约束修正、用同类跨视频任务重新验证前，Grounding 验收项仍开放。此次审查核对了工具返回、时间戳及答案；未独立标注 VLM 输出中的角色身份或全部画面细节。未启动 P1。


## 单时刻越界修复后的放行复核

**P0.1 决策更新为 GO，可进入 P1。** 本次只完成基线验收，P1 尚未启动。

在 agent/frame_fallback.py 中，对能确定的中文单时刻画面查询，使用版本匹配的元信息判定越界。若先收到越界报错，有限地请求当前视频元信息。回退描述同时匹配当前视频最后一帧、本轮提取证据、截图路径、实际时间和已回答的 VQA 观察。失败或不匹配时仅报告已确认的时长及观察缺口。正常时间点继续走原 Controller；config/prompts.py 对普通视觉回答也要求注明观察范围。

40 项回归全部通过，涵盖原 36 项和 tests/test_frame_fallback.py 中 4 项新增回归。真实 stdio 和模型测试在同一会话中先后处理两段不同视频：

| 查询 | Controller 调用 | 确认业务执行 | Schema Recovery | 图内秒数 |
|---|---:|---:|---:|---:|
| traffic.mp4 第3秒的画面是什么？ | 1 | 3 | 0 | 12.39 |
| test.mp4 第12秒的画面是什么？ | 1 | 3 | 0 | 5.80 |

两次答复均明确区分请求时刻和实际观察时刻，未追加全片判断。运行记录保存在 outputs/p0_static/fallback/recheck，逐次性能已纳入 comparison.csv。VQA 对帧内内容的判断仍是模型观察；本次范围约束未独立评估每项语义细节。
