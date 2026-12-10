
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv(override=False)


def create_llm():

    return ChatOpenAI(
        model=os.getenv(
            "LLM_MODEL", "qwen-plus"
        ),
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL"),
        temperature=0.1,
        timeout=60,
        max_retries=2,
        extra_body={
            "enable_thinking": False
        }
    )
