
import os
import numpy as np

from dotenv import load_dotenv
from openai import OpenAI

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(
    dotenv_path=PROJECT_ROOT / ".env",
    override=False
)


class TextEncoder:

    def __init__(self):

        self.model = os.getenv(
            "TOOL_EMBEDDING_MODEL",
            "text-embedding-v4"
        )

        self.dimension = int(
            os.getenv(
                "TOOL_EMBEDDING_DIM",
                "512"
            )
        )

        self.client = OpenAI(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url=os.getenv("DASHSCOPE_BASE_URL"),
            timeout=30,
            max_retries=2
        )

    def encode(self, texts, *, usage_log=None):

        if not texts:
            raise ValueError("文本列表不能为空")

        embeddings = []

        batch_size = 10

        for start in range(
            0, len(texts), batch_size
        ):

            batch = texts[
                start:start + batch_size
            ]

            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
                dimensions=self.dimension,
                encoding_format="float"
            )

            if usage_log is not None:
                usage_log.append(response.usage.model_dump() if response.usage else None)

            items = sorted(
                response.data,
                key=lambda item: item.index
            )

            if len(items) != len(batch):
                raise RuntimeError("Embedding数量不匹配")

            embeddings.extend([
                item.embedding
                for item in items
            ])

        vectors = np.asarray(
            embeddings,
            dtype=np.float32
        )

        # L2 Normalization
        norms = np.linalg.norm(
            vectors,
            axis=1,
            keepdims=True
        )

        vectors = vectors / np.maximum(
            norms, 1e-12
        )

        return np.ascontiguousarray(
            vectors,
            dtype=np.float32
        )
