
import asyncio

from langgraph.errors import GraphRecursionError

from clients.mcp_client import connect_mcp_tools
from agent.dynamic_tool_agent import DynamicToolAgent


async def main():

    async with connect_mcp_tools() as tools:

        agent = DynamicToolAgent(tools)

        print("=" * 60)
        print("Video Intelligence Agent v1.0")
        print("MCP + Dynamic Tool Retrieval + Context Engineering")
        print("输入 exit 退出")
        print("输入 reset 开启新会话")
        print("=" * 60)

        while True:

            user_input = await asyncio.to_thread(
                input, "\nUser: "
            )

            user_input = user_input.strip()

            if user_input.lower() == "exit":
                break

            if user_input.lower() == "reset":

                agent.reset()

                print("[System] New session")

                continue

            if not user_input:
                continue

            try:

                answer = await agent.run(
                    user_input
                )

                print(f"\nAgent: {answer}")

            except GraphRecursionError:

                print("[Error] Recursion limit")

                agent.reset()

            except Exception as exc:

                print(f"[Error] {exc}")

                agent.reset()


if __name__ == "__main__":

    asyncio.run(main())
