"""Run one arm against a shared real initial sample. No reference-answer input."""
import argparse
import asyncio
import json
import os
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from agent.dynamic_tool_agent import DynamicToolAgent
from agent.goal_tracking import collect_evidence
from clients.mcp_connection_manager import MCPConnectionManager

QUERY = ("分析 data/videos/big_buck_bunny.mp4 的主要故事阶段、关键角色和跨帧身份、重要关系、冲突起因、发展与解决。"
         "初始全片12帧均匀采样和逐帧观察已提供。为每阶段给出真实截图路径和时间戳，区分观察、推断和未知。"
         "输出可独立阅读的报告。")


class ExperimentAgent(DynamicToolAgent):
    def initial_state(self, user_input, run_id):
        state = super().initial_state(user_input,run_id)
        for record in self.sample["records"]:
            call = record["call"]
            msg = ToolMessage(name=call["name"], tool_call_id=call["id"],
                              content=json.dumps(record["data"],ensure_ascii=False))
            state["messages"].extend([AIMessage(content="",tool_calls=[call]),msg])
            collect_evidence(state["evidence_bank"],msg,call["args"])
            state["video_records"], state["active_video"] = self.state_manager.update(state,call["name"],msg.content)
        return state


async def run(root, arm):
    sample = json.loads((root/"initial.json").read_text())
    directory = root/arm
    directory.mkdir(exist_ok=False)
    os.environ["VIDEOAGENT_OUTPUT_DIR"] = str(directory)
    manager = MCPConnectionManager()
    try:
        tools = await manager.start() if arm in "CDE" else []
        from observability.resource_tracker import ResourceTracker
        agent = ExperimentAgent(tools,mcp_manager=manager,tracker=ResourceTracker(directory/"traces"))
        agent.execution_mode = arm
        agent.history_batches = 2
        agent.sample = sample
        answer = await agent.run(QUERY)
        state = await agent.get_state()
        (directory/"report.md").write_text(str(answer))
        (directory/"state.json").write_text(json.dumps({k:v for k,v in state.items() if k not in
            {"messages","video_records","report_draft"}},ensure_ascii=False,indent=2))
    finally:
        await manager.close()


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("arm",choices=list("ABCDE"))
    args=p.parse_args()
    asyncio.run(run(args.directory,args.arm))
