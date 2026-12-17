
import asyncio

from langgraph.errors import GraphRecursionError

from clients.mcp_connection_manager import MCPConnectionManager
from agent.deep_agent import VideoDeepAgent


async def main():

    manager = MCPConnectionManager()
    tools = await manager.start()
    try:
        agent = VideoDeepAgent(tools, mcp_manager=manager)

        print("=" * 60)
        print("Video Intelligence Agent v1.0")
        print("LangChain Deep Agents + MCP")
        print("输入 exit 退出")
        print("输入 reset 开启新会话；输入 /paste 后可粘贴多行任务，单独一行 /send 提交")
        print("=" * 60)

        while True:

            try:
                user_input = await asyncio.to_thread(input, "\nUser: ")
                if user_input.strip() == "/paste":
                    lines = []
                    while True:
                        line = await asyncio.to_thread(input, "... ")
                        if line.strip() == "/send":
                            break
                        lines.append(line)
                    user_input = "\n".join(lines)
            except EOFError:
                break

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

            except Exception as exc:

                print(f"[Error] {exc}")

    finally:
        await manager.close()


if __name__ == "__main__":

    asyncio.run(main())
