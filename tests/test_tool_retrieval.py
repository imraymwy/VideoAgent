
import asyncio

from clients.mcp_client import connect_mcp_tools
from retrieval.tool_retriever import ToolRetriever


QUERIES = [

    "traffic.mp4的视频时长是多少？",

    "检测视频第一秒的行人数量",

    "分析画面中的颜色和几何形状",

    "统计整个视频中出现多少条汽车轨迹",

    "给出刚才检测结果的全部边界框",

    "查找视频中出现红色汽车的时间",

    "每隔两秒提取一张图片"
]


async def main():

    async with connect_mcp_tools() as tools:

        retriever = ToolRetriever(tools)

        for query in QUERIES:

            selected = retriever.retrieve(
                query=query,
                top_k=2
            )

            print(
                "[Final Tools]",
                [t.name for t in selected]
            )

            print("-" * 60)


if __name__ == "__main__":
    asyncio.run(main())
