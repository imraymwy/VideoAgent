
import os
from pathlib import Path
from threading import Lock
from functools import lru_cache

from dotenv import load_dotenv
from ultralytics import YOLO

load_dotenv(override=False)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DetectorClient:

    def __init__(self):

        self.weights = str(
            PROJECT_ROOT / os.getenv(
                "YOLO_MODEL", "weights/yolo11n.pt"
            )
        )

        self.device = os.getenv(
            "YOLO_DEVICE", "cpu"
        )

        self.model = YOLO(self.weights)

        self.lock = Lock()

    def detect(self, image_path, conf=0.25):

        with self.lock:

            results = self.model.predict(
                source=str(image_path),
                conf=conf,
                device=self.device,
                verbose=False
            )

        return results[0]


@lru_cache(maxsize=1)
def get_detector():

    return DetectorClient()
