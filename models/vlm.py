
import os
import base64
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)


class VLMClient:

    def __init__(self):

        self.model = os.getenv(
            "VLM_MODEL", "qwen3-vl-plus"
        )

        self.client = OpenAI(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url=os.getenv("DASHSCOPE_BASE_URL"),
            timeout=120.0,
            max_retries=2
        )

    @staticmethod
    def encode_image(image_path):

        path = Path(image_path)

        with path.open("rb") as f:
            encoded = base64.b64encode(
                f.read()
            ).decode("utf-8")

        return f"data:image/jpeg;base64,{encoded}"

    def analyze(self, images, question):

        content = []

        for index, item in enumerate(images):

            image_path = item["image_path"]

            timestamp = item.get(
                "timestamp_seconds", "unknown"
            )

            content.append({
                "type": "text",
                "text": (
                    f"Frame {index + 1}, "
                    f"timestamp: {timestamp}s"
                )
            })

            content.append({
                "type": "image_url",
                "image_url": {
                    "url": self.encode_image(image_path)
                }
            })

        content.append({
            "type": "text",
            "text": question
        })

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是专业的视频视觉分析专家。"
                        "请严格依据提供的图片及时间戳回答。"
                        "如果视觉证据不足，应明确说明。"
                        "不得编造不存在的物体或事件。"
                    )
                },
                {
                    "role": "user",
                    "content": content
                }
            ],
            temperature=0.1,
            max_tokens=1024
        )

        usage = (
            response.usage.model_dump()
            if response.usage else {}
        )

        return {
            "model": self.model,
            "answer": response.choices[0].message.content,
            "usage": usage
        }
