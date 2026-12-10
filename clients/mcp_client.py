import os
import sys

from pathlib import Path
from contextlib import asynccontextmanager

from langchain_mcp_adapters.client import (
    MultiServerMCPClient
)

from langchain_mcp_adapters.tools import (
    load_mcp_tools
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def connect_mcp_session():

    client = MultiServerMCPClient({
        "vision": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [
                "-m",
                "mcp_servers.vision_server"
            ],
            "cwd": str(PROJECT_ROOT),
            "env": dict(os.environ)
        }
    })

    async with client.session("vision") as session:

        # tool由load_mcp_tools函数加载，返回一个工具列表，每个工具都是一个MCPTool对象，包含name、description、func等属性，动态发现并加载
        tools = await load_mcp_tools(session)

        print("\n[MCP] Server connected")

        for tool in tools:
            print(f"[MCP Tool] {tool.name}")

        yield session, tools



@asynccontextmanager
async def connect_mcp_tools():
    # Existing CLI entry points keep their original interface.
    async with connect_mcp_session() as (_, tools):
        yield tools
