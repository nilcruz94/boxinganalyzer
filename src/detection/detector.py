from __future__ import annotations

from typing import Any

import numpy as np
from ultralytics import YOLO


class FighterDetector:
    """
    Detector + tracker baseado em Ultralytics YOLO para cenário de boxe.

    Objetivos desta versão:
    - detectar apenas "person";
    - filtrar bounding boxes geometricamente improváveis;
    - reduzir ruído de árbitro, plateia e detecções periféricas;
    - ranquear candidatos mais plausíveis para luta;
    - fornecer metadados ricos para o tracker.

    Observação:
    esta classe não decide sozinha quem é Fighter 1 ou Fighter 2.
    Ela apenas retorna as melhores detecções por frame.
    A identidade persistente continua sendo responsabilidade do tracker.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf: float = 0.35,
        iou: float = 0.50,
        device: str | None = None,
        tracker_config: str = "bytetrack.yaml",
        min_box_area_ratio: float = 0.010,
        max_box_area_ratio: float = 0.45,
        min_box_width: int = 36,
        min_box_height: int = 70,
        min_aspect_ratio: float = 0.20,
        max_aspect_ratio: float = 1.05,
        max_candidates: int = 6,
        edge_margin_ratio: float = 0.025,
        preferred_bottom_zone_ratio: float = 0.52,
        preferred_center_zone_ratio: float = 0.18,
    ) -> None:
        self.model_path = model_path
        self.conf = conf
        self.iou = iou
        self.device = device
        self.tracker_config = tracker_config

        self.min_box_area_ratio = min_box_area_ratio
        self.max_box_area_ratio = max_box_area_ratio
        self.min_box_width = min_box_width
        self.min_box_height = min_box_height
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.max_candidates = max_candidates

        self.edge_margin_ratio = edge_margin_ratio
        self.preferred_bottom_zone_ratio = preferred_bottom_zone_ratio
        self.preferred_center_zone_ratio = preferred_center_zone_ratio

        self.model = YOLO(model_path)
        self.person_class_id = 0

    @staticmethod
    def _clip_box_to_frame(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        frame_width: int,
        frame_height: int,
    ) -> tuple[float, float, float, float] | None:
        x1 = max(0.0, min(float(x1), frame_width - 1.0))
        y1 = max(0.0, min(float(y1), frame_height - 1.0))
        x2 = max(0.0, min(float(x2), frame_width - 1.0))
        y2 = max(0.0, min(float(y2), frame_height - 1.0))

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    @staticmethod
    def _centroid(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def _is_valid_geometry(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        frame_width: int,
        frame_height: int,
    ) -> bool:
        width = x2 - x1
        height = y2 - y1

        if width < self.min_box_width or height < self.min_box_height:
            return False

        frame_area = float(frame_width * frame_height)
        if frame_area <= 0:
            return False

        box_area = float(width * height)
        area_ratio = box_area / frame_area

        if area_ratio < self.min_box_area_ratio:
            return False

        if area_ratio > self.max_box_area_ratio:
            return False

        aspect_ratio = width / height if height > 0 else 0.0
        if aspect_ratio < self.min_aspect_ratio or aspect_ratio > self.max_aspect_ratio:
            return False

        # Boxeador muito "achatado" raramente é válido.
        if height < width:
            return False

        return True

    def _compute_box_features(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        frame_width: int,
        frame_height: int,
    ) -> dict[str, float]:
        width = float(x2 - x1)
        height = float(y2 - y1)
        area = float(width * height)

        center_x, center_y = self._centroid(x1, y1, x2, y2)
        aspect_ratio = width / height if height > 0 else 0.0

        frame_area = float(frame_width * frame_height)
        area_ratio = area / frame_area if frame_area > 0 else 0.0

        left_margin = float(x1)
        right_margin = float(frame_width - x2)
        top_margin = float(y1)
        bottom_margin = float(frame_height - y2)

        center_x_norm = center_x / frame_width if frame_width > 0 else 0.0
        center_y_norm = center_y / frame_height if frame_height > 0 else 0.0
        width_norm = width / frame_width if frame_width > 0 else 0.0
        height_norm = height / frame_height if frame_height > 0 else 0.0

        touches_left = x1 <= 1.0
        touches_right = x2 >= frame_width - 2.0
        touches_top = y1 <= 1.0
        touches_bottom = y2 >= frame_height - 2.0

        return {
            "width": width,
            "height": height,
            "area": area,
            "area_ratio": float(area_ratio),
            "aspect_ratio": float(aspect_ratio),
            "center_x": float(center_x),
            "center_y": float(center_y),
            "center_x_norm": float(center_x_norm),
            "center_y_norm": float(center_y_norm),
            "width_norm": float(width_norm),
            "height_norm": float(height_norm),
            "left_margin": float(left_margin),
            "right_margin": float(right_margin),
            "top_margin": float(top_margin),
            "bottom_margin": float(bottom_margin),
            "touches_left": float(touches_left),
            "touches_right": float(touches_right),
            "touches_top": float(touches_top),
            "touches_bottom": float(touches_bottom),
        }

    def _compute_boxing_prior_score(
        self,
        confidence: float,
        box_features: dict[str, float],
        frame_width: int,
        frame_height: int,
    ) -> float:
        """
        Score heurístico para priorizar candidatos mais prováveis de serem lutadores.

        Ideias principais:
        - boxeadores costumam ficar mais próximos do centro horizontal;
        - costumam ocupar a metade inferior do quadro;
        - costumam ter tamanho intermediário para grande;
        - bordas extremas e topo do quadro são mais suspeitos;
        - árbitro pode aparecer, então este score não elimina sozinho,
          apenas ajuda o tracker a receber detecções melhores.
        """
        score = float(confidence)

        center_x_norm = box_features["center_x_norm"]
        center_y_norm = box_features["center_y_norm"]
        area_ratio = box_features["area_ratio"]
        aspect_ratio = box_features["aspect_ratio"]
        height_norm = box_features["height_norm"]

        # Preferência horizontal pelo centro
        horizontal_center_distance = abs(center_x_norm - 0.5)
        score += max(0.0, 0.18 - horizontal_center_distance)

        # Preferência por região inferior do frame
        if center_y_norm >= self.preferred_bottom_zone_ratio:
            score += 0.12
        elif center_y_norm < 0.35:
            score -= 0.18

        # Pessoas muito pequenas tendem a ser fundo/plateia
        if area_ratio >= 0.03:
            score += 0.12
        elif area_ratio < 0.015:
            score -= 0.18

        # Altura relativa útil
        if height_norm >= 0.34:
            score += 0.08
        elif height_norm < 0.18:
            score -= 0.20

        # Proporção típica de pessoa em luta
        if 0.28 <= aspect_ratio <= 0.72:
            score += 0.06
        else:
            score -= 0.05

        edge_margin_x = frame_width * self.edge_margin_ratio
        edge_margin_y = frame_height * self.edge_margin_ratio

        if box_features["left_margin"] < edge_margin_x:
            score -= 0.07
        if box_features["right_margin"] < edge_margin_x:
            score -= 0.07
        if box_features["top_margin"] < edge_margin_y:
            score -= 0.12

        # Uma pessoa tocando a base ainda pode ser válida.
        # Já tocar topo costuma ser ruim.
        if box_features["touches_top"] >= 1.0:
            score -= 0.10

        # Pequeno bônus se estiver perto do centro "quente" da luta
        if abs(center_x_norm - 0.5) <= self.preferred_center_zone_ratio:
            score += 0.05

        return float(score)

    def _deduplicate_overlapping_detections(
        self,
        detections: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Remove duplicatas quase equivalentes com mesmo track_id.
        Mantém a mais forte.
        """
        if not detections:
            return detections

        best_by_track: dict[int, dict[str, Any]] = {}
        no_track_rows: list[dict[str, Any]] = []

        for det in detections:
            track_id = det["track_id"]
            if track_id is None:
                no_track_rows.append(det)
                continue

            prev = best_by_track.get(track_id)
            if prev is None or det["boxing_score"] > prev["boxing_score"]:
                best_by_track[track_id] = det

        merged = list(best_by_track.values()) + no_track_rows
        return merged

    def track_frame(self, frame: np.ndarray, persist: bool = True) -> list[dict[str, Any]]:
        """
        Recebe um frame (BGR/OpenCV) e retorna uma lista padronizada de detecções.

        Cada item contém:
        - track_id
        - class_id
        - confidence
        - x1, y1, x2, y2
        - width, height, area, area_ratio
        - center_x, center_y
        - aspect_ratio
        - boxing_score
        - frame_width, frame_height
        """
        frame_height, frame_width = frame.shape[:2]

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
            if class_id != self.person_class_id:
                continue

            raw_x1, raw_y1, raw_x2, raw_y2 = xyxy[i].tolist()

            clipped = self._clip_box_to_frame(
                raw_x1,
                raw_y1,
                raw_x2,
                raw_y2,
                frame_width=frame_width,
                frame_height=frame_height,
            )
            if clipped is None:
                continue

            x1, y1, x2, y2 = clipped

            if not self._is_valid_geometry(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                frame_width=frame_width,
                frame_height=frame_height,
            ):
                continue

            confidence = float(confs[i])
            box_features = self._compute_box_features(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                frame_width=frame_width,
                frame_height=frame_height,
            )
            boxing_score = self._compute_boxing_prior_score(
                confidence=confidence,
                box_features=box_features,
                frame_width=frame_width,
                frame_height=frame_height,
            )

            detections.append(
                {
                    "track_id": None if track_ids[i] is None else int(track_ids[i]),
                    "class_id": class_id,
                    "confidence": confidence,
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2),
                    "width": float(box_features["width"]),
                    "height": float(box_features["height"]),
                    "area": float(box_features["area"]),
                    "area_ratio": float(box_features["area_ratio"]),
                    "aspect_ratio": float(box_features["aspect_ratio"]),
                    "center_x": float(box_features["center_x"]),
                    "center_y": float(box_features["center_y"]),
                    "center_x_norm": float(box_features["center_x_norm"]),
                    "center_y_norm": float(box_features["center_y_norm"]),
                    "height_norm": float(box_features["height_norm"]),
                    "width_norm": float(box_features["width_norm"]),
                    "left_margin": float(box_features["left_margin"]),
                    "right_margin": float(box_features["right_margin"]),
                    "top_margin": float(box_features["top_margin"]),
                    "bottom_margin": float(box_features["bottom_margin"]),
                    "touches_left": bool(box_features["touches_left"]),
                    "touches_right": bool(box_features["touches_right"]),
                    "touches_top": bool(box_features["touches_top"]),
                    "touches_bottom": bool(box_features["touches_bottom"]),
                    "boxing_score": float(boxing_score),
                    "frame_width": int(frame_width),
                    "frame_height": int(frame_height),
                }
            )

        detections = self._deduplicate_overlapping_detections(detections)

        # Ordenação principal por plausibilidade de luta, depois confiança e posição
        detections.sort(
            key=lambda d: (
                -float(d["boxing_score"]),
                -float(d["confidence"]),
                float(d["center_x"]),
                float(d["center_y"]),
            )
        )

        if self.max_candidates > 0:
            detections = detections[: self.max_candidates]

        return detections