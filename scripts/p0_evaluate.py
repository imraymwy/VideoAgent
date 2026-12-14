"""Run live P0 graph trials with a fresh MCP stdio session."""
import asyncio
import json
import sys
import os
import time
from pathlib import Path

from agent.dynamic_tool_agent import DynamicToolAgent
from clients.mcp_connection_manager import MCPConnectionManager
from observability.resource_tracker import ResourceTracker


async def main():
    destination = Path(os.getenv("P0_EVAL_DIR", "outputs/p0"))
    manager = MCPConnectionManager()
    try:
        agent = DynamicToolAgent(await manager.start(), mcp_manager=manager,
                                 tracker=ResourceTracker(destination / "traces"))
        for query in sys.argv[1:]:
            if query == "--reset":
                agent.reset()
                continue
            start = time.perf_counter()
            answer = await agent.run(query)
            state = (await agent.graph.aget_state({"configurable":{"thread_id":agent.thread_id}})).values
            row = {k: state.get(k) for k in ("task_mode","completion_status","tool_calls","llm_calls","input_tokens","output_tokens","expert_tokens","selected_tool_names")}
            row.update(query=query, answer=answer, latency=time.perf_counter()-start)
            with (destination / "results.jsonl").open("a") as output:
                print(json.dumps(row, ensure_ascii=False), file=output)
    finally:
        await manager.close()


if __name__ == "__main__":
    asyncio.run(main())
