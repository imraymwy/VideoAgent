# P0 修改前审计

main_dynamic.py 通过 MCPConnectionManager.start 获取工具，然后调用 DynamicToolAgent.run。run 初始化任务字段，LangGraph checkpoint 合并会话字段，START 直接进入 agent_node。ContextBuilder 选历史消息和 VideoRecord，模型输出请求，execute_node 校验、加载或执行工具，再更新状态并条件路由。

1. initial_state 在启用 retrieval 时省略 selected_tool_names，既没有调用 BM25，也没有清除上一任务绑定。
2. catalog 将未绑定工具名提供给模型。bind_tools 提供 schema，但模型仍可输出任意名称。execute_node 按本轮 allowed_names 拒绝并可加载 schema，下一轮才执行。
3. context_selector.VIDEO_PATTERN 不含空格，仅在上下文选择阶段提取路径。path_utils.resolve_video_path 只检查精确文件，用户文本缺少统一解析过程。
4. agent_node 把 write_todos 加到常规绑定，提示词还要求交付前更新 Todo。是否规划基本依赖模型。
5. 澄清没有独立状态。无工具回复若有开放 Todo，先存 report_draft，continue_plan 条件边再回 agent。
6. update_plan 校验稳定 ID 与范围变更。execute_node 比较完整列表，只在不同时记版本，但相同计划仍记 todo_update 并返回成功。
7. StateManager.update 写入 metadata，读取主要依靠 ContextBuilder 提示模型。执行器只对少数帧/VQA 工具查当前证据签名，没有元信息缓存分支。
8. stalled_steps 依赖 progress 以及 schema 名称变化。新增证据条目、计划/反思更新等可重置它，重复调用产生新证据编号也可能被算作进展。
9. 开放 Todo 会触发一次强制计划核对；再次停下则生成 partial_result。模式 E 的开放子任务也有单独继续路径。
10. 时间、调用和 token 预算、工具调度、MCP 恢复、schema 校验及图边由代码控制。是否先搜索、是否做视觉观测、是否需要提问和证据语义判断主要依赖模型。partial_result 将预算、基础设施错误和停滞都写作 partial。

原有测试覆盖 discovery、stdio、断线恢复、计划、上下文、API 和 SSE。test_tool_disclosure 中首次空绑定和跨轮继承的断言与 P0 新要求冲突。
