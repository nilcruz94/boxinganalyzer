from __future__ import annotations

from typing import Any

import numpy as np
from ultralytics import YOLO


class FighterDetector:
    """
    Detector + tracker baseado em Ultralytics YOLO.

    No começo, usamos a própria função .track() do YOLO para:
    - detectar pessoas
    - manter track IDs entre frames

    Depois, esses track IDs serão convertidos em fighter_id (1, 2)
    pela camada de tracker.py.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf: float = 0.35,
        iou: float = 0.50,
        device: str | None = None,
        tracker_config: str = "bytetrack.yaml",
    ) -> None:
        self.model_path = model_path
        self.conf = conf
        self.iou = iou
        self.device = device
        self.tracker_config = tracker_config

        # YOLO carrega pesos automaticamente.
        # Na primeira vez, se o arquivo não existir localmente,
        # ele pode baixar da internet.
        self.model = YOLO(model_path)

        # Classe 0 no COCO = person
        self.person_class_id = 0

    def track_frame(self, frame: np.ndarray, persist: bool = True) -> list[dict[str, Any]]:
        """
        Recebe um frame (numpy array BGR do OpenCV) e retorna uma lista
        de detecções no formato padronizado.

        Cada item retornado contém:
        - track_id
        - class_id
        - confidence
        - x1, y1, x2, y2
        """

        results = self.model.track(
            source=frame,
            persist=persist,
            verbose=False,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            tracker=self.tracker_config,
            classes=[self.person_class_id],
        )

        if not results:
            return []

        result = results[0]
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)

        if boxes.id is not None:
            track_ids = boxes.id.int().cpu().tolist()
        else:
            track_ids = [None] * len(xyxy)

        detections: list[dict[str, Any]] = []

        for i in range(len(xyxy)):
            class_id = int(classes[i])

            # Segurança extra: manter apenas "person"
            if class_id != self.person_class_id:
                continue

            x1, y1, x2, y2 = xyxy[i].tolist()

            detections.append(
                {
                    "track_id": None if track_ids[i] is None else int(track_ids[i]),
                    "class_id": class_id,
                    "confidence": float(confs[i]),
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2),
                }
            )

        # Ordem determinística
        detections.sort(key=lambda d: (d["x1"], d["y1"]))
        return detections