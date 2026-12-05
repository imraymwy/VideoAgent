import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL")
model = os.getenv("LLM_MODEL", "qwen-plus")

assert api_key, "API Key 未配置"
assert base_url, "Base URL 未配置"

print("API Key:", api_key[:3] + "****" + api_key[-4:])
print("Base URL:", base_url)
print("Model:", model)

client = OpenAI(
    api_key=api_key,
    base_url=base_url,
    timeout=30.0,
    max_retries=0
)

response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "user",
            "content": "你好，请简单介绍一下你自己。"
        }
    ],
    temperature=0.1
)

print("\n模型回复:")
print(response.choices[0].message.content)

print("\nToken 使用情况:")
print(response.usage)

print("\nAPI 连接测试成功！")
