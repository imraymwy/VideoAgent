
import json

from models.llm import LLMClient
from tools.registry import TOOL_SCHEMAS, TOOL_FUNCTIONS


class SimpleAgent:

    def __init__(self):

        self.llm = LLMClient()

        self.system_prompt = (
            "你是一个专业的视频分析Agent。"
            "你可以调用工具获取真实的视频信息。"
            "不得编造工具执行结果。"
            "如果工具执行失败，必须如实说明。"
        )

    def run(self, user_input: str):

        messages = [
            {
                "role": "system",
                "content": self.system_prompt
            },
            {
                "role": "user",
                "content": user_input
            }
        ]

        # 1. LLM 决定是否调用工具
        response = self.llm.chat(
            messages,
            tools=TOOL_SCHEMAS
        )

        # 2. 不需要调用工具，直接返回
        if not response.tool_calls:
            return response.content

        # 3. 保存 LLM 的工具调用请求
        messages.append({
            "role": "assistant",
            "content": response.content,
            "tool_calls": [
                call.model_dump(exclude_none=True)
                for call in response.tool_calls
            ]
        })

        # 4. 执行 LLM 请求的工具
        for tool_call in response.tool_calls:

            name = tool_call.function.name

            print(f"\n[Tool Call] {name}")

            try:
                arguments = json.loads(
                    tool_call.function.arguments
                )

                print(f"[Arguments] {arguments}")

                if name not in TOOL_FUNCTIONS:
                    raise ValueError(
                        f"Unknown tool: {name}"
                    )

                result = TOOL_FUNCTIONS[name](
                    **arguments
                )

            except Exception as exc:
                result = {"error": str(exc)}

            print(f"[Observation] {result}")

            # 5. 将工具结果放入上下文
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(
                    result,
                    ensure_ascii=False
                )
            })

        # 6. LLM 根据工具结果生成回答
        final_response = self.llm.chat(messages)

        return final_response.content
