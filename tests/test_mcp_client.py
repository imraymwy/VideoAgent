
import asyncio
import os
import sys
import json
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


PROJECT_ROOT = Path(__file__).resolve().parents[1]


async def main():

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "mcp_servers.vision_server"
        ],
        cwd=str(PROJECT_ROOT),
        env=dict(os.environ)
    )

    async with stdio_client(server_params) as (
        read_stream,
        write_stream
    ):

        async with ClientSession(
            read_stream,
            write_stream
        ) as session:

            # 1. 初始化连接
            await session.initialize()

            print("\nMCP连接成功")

            # 2. 动态发现工具
            response = await session.list_tools()

            print("\nAvailable Tools:")

            for tool in response.tools:
                print(f"- {tool.name}")
                print(json.dumps(
                    tool.inputSchema,
                    ensure_ascii=False,
                    indent=2
                ))

            # 3. 调用指定工具
            result = await session.call_tool(
                "get_video_info",
                arguments={
                    "video_path": "traffic.mp4"
                }
            )

            print("\nTool Result:")

            print(result.model_dump_json(
                indent=2
            ))


if __name__ == "__main__":
    asyncio.run(main())
