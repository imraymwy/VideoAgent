
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=False)


class LLMClient:

    def __init__(self):
        self.model = os.getenv("LLM_MODEL", "qwen-plus")

        self.client = OpenAI(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url=os.getenv("DASHSCOPE_BASE_URL"),
            timeout=60.0,
            max_retries=2
        )

    def chat(self, messages, tools=None):

        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1
        }

        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = self.client.chat.completions.create(
            **kwargs
        )

        return response.choices[0].message
