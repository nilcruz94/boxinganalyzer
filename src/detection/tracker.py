from __future__ import annotations

from typing import Any


class BoxingTracker:
    """
    Converte track IDs brutos do detector em fighter_id estáveis (1, 2).

    Estratégia:
    - se o track_id já foi visto, reutiliza o fighter_id correspondente
    - se for um track_id novo:
        - se ainda houver slot livre, cria fighter_id novo
        - se já houver 2 lutadores cadastrados, associa ao mais próximo
          pela posição do centro da caixa

    Isso não é perfeito, mas é uma base muito boa para o nível inicial/médio.
    """

    def __init__(self, max_fighters: int = 2) -> None:
        self.max_fighters = max_fighters
        self.track_to_fighter: dict[int, int] = {}
        self.fighter_last_centroid: dict[int, tuple[float, float]] = {}
        self.next_fighter_id = 1

    @staticmethod
    def _centroid(det: dict[str, Any]) -> tuple[float, float]:
        cx = (det["x1"] + det["x2"]) / 2.0
        cy = (det["y1"] + det["y2"]) / 2.0
        return cx, cy

    @staticmethod
    def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    def _get_free_fighter_id(self, used_fighters: set[int]) -> int | None:
        for fighter_id in range(1, self.max_fighters + 1):
            if fighter_id not in self.fighter_last_centroid and fighter_id not in used_fighters:
                return fighter_id
        return None

    def _get_nearest_fighter_id(
        self,
        det: dict[str, Any],
        used_fighters: set[int],
    ) -> int:
        det_centroid = self._centroid(det)

        candidates = [
            fighter_id
            for fighter_id in self.fighter_last_centroid.keys()
            if fighter_id not in used_fighters
        ]

        if not candidates:
            # fallback extremo
            return 1

        best_fighter_id = min(
            candidates,
            key=lambda fighter_id: self._distance(det_centroid, self.fighter_last_centroid[fighter_id]),
        )
        return best_fighter_id

    def _resolve_fighter_id(
        self,
        det: dict[str, Any],
        used_fighters: set[int],
    ) -> int:
        raw_track_id = det.get("track_id")

        # Caso ideal: track_id já conhecido
        if raw_track_id is not None and raw_track_id in self.track_to_fighter:
            mapped_fighter = self.track_to_fighter[raw_track_id]
            if mapped_fighter not in used_fighters:
                return mapped_fighter

        # Se ainda houver slot livre, criar novo fighter_id
        free_fighter_id = self._get_free_fighter_id(used_fighters)
        if free_fighter_id is not None:
            return free_fighter_id

        # Caso contrário, associar ao lutador mais próximo
        return self._get_nearest_fighter_id(det, used_fighters)

    def update(
        self,
        frame_index: int,
        detections: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Recebe as detecções do frame e devolve linhas prontas para CSV:
        - frame
        - fighter_id
        - track_id
        - x1, y1, x2, y2
        - confidence
        - class_id
        """

        if not detections:
            return []

        # Limitamos aos 2 alvos mais confiáveis
        # para o caso do detector ver juiz, plateia etc.
        detections = sorted(detections, key=lambda d: d["confidence"], reverse=True)[: self.max_fighters]

        # Se for o primeiro frame útil, ordenar da esquerda para a direita
        # ajuda a definir fighter 1 e fighter 2 de forma previsível.
        if not self.fighter_last_centroid:
            detections = sorted(detections, key=lambda d: d["x1"])

        used_fighters: set[int] = set()
        rows: list[dict[str, Any]] = []

        for det in detections:
            fighter_id = self._resolve_fighter_id(det, used_fighters)
            used_fighters.add(fighter_id)

            centroid = self._centroid(det)
            self.fighter_last_centroid[fighter_id] = centroid

            raw_track_id = det.get("track_id")
            if raw_track_id is not None:
                self.track_to_fighter[int(raw_track_id)] = fighter_id

            rows.append(
                {
                    "frame": int(frame_index),
                    "fighter_id": int(fighter_id),
                    "track_id": None if raw_track_id is None else int(raw_track_id),
                    "x1": int(round(det["x1"])),
                    "y1": int(round(det["y1"])),
                    "x2": int(round(det["x2"])),
                    "y2": int(round(det["y2"])),
                    "confidence": float(det["confidence"]),
                    "class_id": int(det["class_id"]),
                }
            )

        rows.sort(key=lambda r: r["fighter_id"])
        return rows