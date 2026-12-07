
import asyncio

from langgraph.errors import GraphRecursionError

from clients.mcp_client import connect_mcp_tools
from agent.mcp_agent import MCPAgent


async def main():

    async with connect_mcp_tools() as tools:

        agent = MCPAgent(tools)

        print("=" * 55)
        print("Video Intelligence Agent v0.7")
        print("LangGraph + MCP + Multi-Expert Tools")
        print("输入 exit 退出")
        print("输入 reset 开启新会话")
        print("=" * 55)

        while True:

            user_input = await asyncio.to_thread(
                input,
                "\nUser: "
            )

            user_input = user_input.strip()

            if user_input.lower() == "exit":
                break

            if user_input.lower() == "reset":

                agent.reset()

                print("[System] 已开启新会话")

                continue

            if not user_input:
                continue

            try:

                answer = await agent.run(
                    user_input
                )

                print(f"\nAgent: {answer}")

            except GraphRecursionError:

                print("[Error] 达到最大执行步数")

                agent.reset()

            except Exception as exc:

                print(f"[Error] {exc}")

                agent.reset()


if __name__ == "__main__":
    asyncio.run(main())
