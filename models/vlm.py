
import os
import json
import base64
from pathlib import Path
import time
from dotenv import load_dotenv
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(
    PROJECT_ROOT / ".env",
    override=False
)


VLM_SYSTEM_PROMPT = """
You are a professional visual analysis expert.

Analyze the provided images according to the user's question.

Evidence requirements:
- Base your answers strictly on the provided images.
- Do not invent objects, attributes or events.
- Clearly indicate uncertainty when visual evidence is insufficient.
- Do not infer continuous temporal behavior from sparse frames.
- Distinguish direct visual observations from interpretations.

Output requirements:
- Provide an individual observation for EVERY supplied image.
- Even if the question refers to a single image, apply the
  question to every supplied image.
- Use the exact provided frame_id.
- Do not omit or duplicate frame IDs.
- If a frame cannot be assessed, use status "uncertain".
- Return only a valid JSON object.

Required JSON structure:

{
    "observations": [
        {
            "frame_id": 1,
            "status": "answered",
            "answer": "Visual evidence for this frame."
        }
    ],
    "summary": "Overall answer based on the supplied images."
}

Allowed observation statuses:
- answered
- uncertain

The summary should integrate the individual observations
and answer the original question.

Respond in the language of the user's question.
"""


class VLMClient:

    def __init__(self):

        self.model = os.getenv(
            "VLM_MODEL",
            "qwen3-vl-plus"
        )

        self.client = OpenAI(
            api_key=os.getenv(
                "DASHSCOPE_API_KEY"
            ),
            base_url=os.getenv(
                "DASHSCOPE_BASE_URL"
            ),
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

        return (
            f"data:image/jpeg;base64,{encoded}"
        )

    @staticmethod
    def parse_response(text):

        if not isinstance(text, str):
            return None

        text = text.strip()

        # 兼容模型返回 Markdown JSON 代码块。
        if text.startswith("```"):

            lines = text.splitlines()

            if len(lines) >= 3 and lines[-1].strip() == "```":

                text = "\n".join(
                    lines[1:-1]
                ).strip()

        try:

            result = json.loads(text)

            if isinstance(result, dict):
                return result

        except (ValueError, TypeError):

            pass

        return None

    def analyze(self, images, question):

        content = []

        for index, item in enumerate(
            images,
            start=1
        ):

            timestamp = item.get(
                "timestamp_seconds",
                "unknown"
            )

            content.append({
                "type": "text",
                "text": (
                    f"frame_id: {index}\n"
                    f"timestamp: {timestamp}s"
                )
            })

            content.append({
                "type": "image_url",
                "image_url": {
                    "url": self.encode_image(
                        item["image_path"]
                    )
                }
            })

        content.append({
            "type": "text",
            "text": (
                f"Question: {question}\n\n"
                f"There are {len(images)} input images.\n"
                "Answer the question for every image "
                "individually, then provide an overall "
                "summary.\n"
                "Return observations for all frame IDs "
                f"from 1 to {len(images)}.\n"
                "Return valid JSON only."
            )
        })
        model_start = time.perf_counter()
        response = (
            self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": VLM_SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": content
                    }
                ],
                temperature=0.1,
                max_tokens=4096
            )
        )
        model_elapsed = (
            time.perf_counter() - model_start
        )

        choice = response.choices[0]

        raw_answer = (
            choice.message.content or ""
        )

        structured_answer = (
            self.parse_response(raw_answer)
        )

        usage = (
            response.usage.model_dump()
            if response.usage else {}
        )

        return {
            "model": self.model,
            "answer": raw_answer,
            "structured_answer": structured_answer,
            "finish_reason": choice.finish_reason,
            "usage": usage,
            "model_latency_seconds": model_elapsed
        }
