
import os
from threading import Lock
from functools import lru_cache
from pathlib import Path

import torch
import numpy as np

from PIL import Image
from dotenv import load_dotenv
from transformers import CLIPModel, CLIPProcessor

load_dotenv(override=False)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CLIPEncoder:

    def __init__(self):

        model_path = PROJECT_ROOT / os.getenv(
            "CLIP_MODEL", "weights/clip"
        )

        self.device = os.getenv(
            "CLIP_DEVICE", "cpu"
        )

        self.processor = CLIPProcessor.from_pretrained(
            str(model_path)
        )

        self.model = CLIPModel.from_pretrained(
            str(model_path)
        ).to(self.device).eval()

        self.lock = Lock()

    @staticmethod
    def normalize(features):

        features = torch.nn.functional.normalize(
            features,
            p=2,
            dim=-1
        )

        return np.ascontiguousarray(
            features.detach().cpu().numpy(),
            dtype=np.float32
        )

    @torch.inference_mode()
    def encode_images(self, image_paths, batch_size=None):

        if batch_size is None:
            batch_size = 1 if self.device == "cpu" else 8
        embeddings = []

        with self.lock:

            for start in range(
                0, len(image_paths), batch_size
            ):

                batch = image_paths[
                    start:start + batch_size
                ]

                images = []

                for path in batch:

                    with Image.open(path) as image:
                        images.append(
                            image.convert("RGB")
                        )

                inputs = self.processor(
                    images=images,
                    return_tensors="pt"
                ).to(self.device)

                features = self.model.get_image_features(
                    **inputs
                )

                embeddings.append(
                    self.normalize(features)
                )

        return np.concatenate(
            embeddings,
            axis=0
        )

    @torch.inference_mode()
    def encode_text(self, texts):

        with self.lock:

            inputs = self.processor(
                text=texts,
                padding=True,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)

            features = self.model.get_text_features(
                **inputs
            )

            return self.normalize(features)


@lru_cache(maxsize=1)
def get_clip_encoder():

    return CLIPEncoder()
