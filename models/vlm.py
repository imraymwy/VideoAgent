
import os
import json
import base64
import io
from PIL import Image
from config.visual import MAX_SIDE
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

        with Image.open(path) as image:
            if max(image.size) > MAX_SIDE:
                image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                image.convert("RGB").save(buffer, format="JPEG", quality=90)
                raw = buffer.getvalue()
            else:
                raw = path.read_bytes()
        encoded = base64.b64encode(raw).decode("ascii")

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

    def analyze_clip(self, path, question):
        url = "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        started = time.monotonic()
        result = self.client.chat.completions.create(
            model=self.model, temperature=0.1, max_tokens=650,
            messages=[{"role": "system", "content": "Describe only visible evidence in this silent clip. "
                       "Return JSON with status observed or uncertain and a string observation. "
                       "Use the language of the question."},
                      {"role": "user", "content": [{"type": "video_url", "video_url": {"url": url}},
                                                   {"type": "text", "text": question}]}])
        choice = result.choices[0]
        return {"model": result.model, "request_id": result.id, "finish_reason": choice.finish_reason,
                "provider_response": choice.message.content,
                "structured_answer": self.parse_response(choice.message.content),
                "usage": result.usage.model_dump() if result.usage else {},
                "model_latency_seconds": time.monotonic() - started}

    def select_panels(self, images, question):
        """Find relevant source panels; their labels and times are resolved by the caller."""
        content = [{"type": "image_url", "image_url": {"url": self.encode_image(i["image_path"])}}
                   for i in images]
        content.append({"type": "text", "text": question})
        started = time.monotonic()
        result = self.client.chat.completions.create(
            model=self.model, temperature=0.1, max_tokens=650,
            messages=[{"role":"system","content":
                "Select candidate panels from these chronological, numbered contact sheets. "
                "For character inventories choose clear ensemble shots and distinguishing appearances; "
                "prefer simultaneous appearances over separate shots of similar individuals. "
                "For events find the actual mechanism, who is beside it and what changes. "
                "Flight alone is weak evidence: consider alternative setups, including earlier scenes. "
                "Rank the clearest evidence of the initiating mechanism first for event questions. Select up to eight useful, diverse panels. Only copy visible numeric panel IDs. "
                'Return JSON {"panels":[{"id":1,"cue":"brief directly visible feature"}]}. '
                "These are leads for close inspection. Do not give a final answer."},
                {"role":"user","content":content}],
        )
        return {**(self.parse_response(result.choices[0].message.content) or {}),
                "usage": result.usage.model_dump() if result.usage else {}, "model": result.model,
                "request_id": result.id, "model_latency_seconds": time.monotonic() - started}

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
            "model": response.model,
            "request_id": response.id,
            "answer": raw_answer,
            "structured_answer": structured_answer,
            "finish_reason": choice.finish_reason,
            "usage": usage,
            "model_latency_seconds": model_elapsed
        }
