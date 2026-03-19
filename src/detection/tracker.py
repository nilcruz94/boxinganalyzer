from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math


@dataclass
class TrackState:
    raw_track_id: int
    fighter_id: int | None = None
    first_seen_frame: int = 0
    last_seen_frame: int = 0
    seen_count: int = 0
    active_streak: int = 0
    missed_count: int = 0
    avg_confidence: float = 0.0
    avg_boxing_score: float = 0.0
    last_centroid: tuple[float, float] | None = None
    last_bbox: tuple[float, float, float, float] | None = None
    last_area: float = 0.0
    last_height: float = 0.0
    last_width: float = 0.0


@dataclass
class FighterMemory:
    fighter_id: int
    last_centroid: tuple[float, float] | None = None
    last_bbox: tuple[float, float, float, float] | None = None
    last_area: float = 0.0
    last_height: float = 0.0
    last_width: float = 0.0
    last_seen_frame: int = -1
    current_track_id: int | None = None


class BoxingTracker:
    """
    Tracker heurístico refinado para boxe.

    Ideias centrais:
    - manter apenas os 2 alvos principais;
    - favorecer tracks estáveis e com bom boxing_score;
    - usar continuidade espacial + tamanho + histórico;
    - reduzir troca de identidade em cruzamentos;
    - tolerar troca de raw_track_id do ByteTrack.

    Observação:
    isto ainda é um tracker heurístico.
    O salto grande de qualidade vem quando você tiver:
    - detector custom fighter/referee;
    - dados rotulados;
    - modelo treinado para ação e/ou multi-object tracking mais específico.
    """

    def __init__(
        self,
        max_fighters: int = 2,
        stale_frames: int = 45,
        fighter_memory_stale_frames: int = 60,
        max_reid_distance: float = 180.0,
        max_size_ratio_change: float = 2.35,
        bootstrap_min_confidence: float = 0.20,
        bootstrap_min_boxing_score: float = 0.15,
        preserve_track_bonus: float = 2.2,
        reid_spatial_bonus: float = 2.0,
        track_history_bonus: float = 1.4,
    ) -> None:
        self.max_fighters = max_fighters
        self.stale_frames = stale_frames
        self.fighter_memory_stale_frames = fighter_memory_stale_frames
        self.max_reid_distance = max_reid_distance
        self.max_size_ratio_change = max_size_ratio_change
        self.bootstrap_min_confidence = bootstrap_min_confidence
        self.bootstrap_min_boxing_score = bootstrap_min_boxing_score
        self.preserve_track_bonus = preserve_track_bonus
        self.reid_spatial_bonus = reid_spatial_bonus
        self.track_history_bonus = track_history_bonus

        self.track_registry: dict[int, TrackState] = {}
        self.fighter_memory: dict[int, FighterMemory] = {
            fighter_id: FighterMemory(fighter_id=fighter_id)
            for fighter_id in range(1, max_fighters + 1)
        }

    @staticmethod
    def _centroid(det: dict[str, Any]) -> tuple[float, float]:
        if "center_x" in det and "center_y" in det:
            return float(det["center_x"]), float(det["center_y"])
        cx = (float(det["x1"]) + float(det["x2"])) / 2.0
        cy = (float(det["y1"]) + float(det["y2"])) / 2.0
        return cx, cy

    @staticmethod
    def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.dist(a, b)

    @staticmethod
    def _bbox_area(det: dict[str, Any]) -> float:
        if "area" in det:
            return float(det["area"])
        width = max(0.0, float(det["x2"]) - float(det["x1"]))
        height = max(0.0, float(det["y2"]) - float(det["y1"]))
        return width * height

    @staticmethod
    def _bbox_height(det: dict[str, Any]) -> float:
        if "height" in det:
            return float(det["height"])
        return max(0.0, float(det["y2"]) - float(det["y1"]))

    @staticmethod
    def _bbox_width(det: dict[str, Any]) -> float:
        if "width" in det:
            return float(det["width"])
        return max(0.0, float(det["x2"]) - float(det["x1"]))

    @staticmethod
    def _safe_ratio(a: float, b: float) -> float:
        if a <= 0.0 or b <= 0.0:
            return 9999.0
        return max(a, b) / min(a, b)

    def _prune_stale_tracks(self, frame_index: int) -> None:
        stale_ids: list[int] = []

        for raw_track_id, state in self.track_registry.items():
            if frame_index - state.last_seen_frame > self.stale_frames:
                stale_ids.append(raw_track_id)

        for raw_track_id in stale_ids:
            state = self.track_registry[raw_track_id]

            if state.fighter_id is not None:
                mem = self.fighter_memory.get(state.fighter_id)
                if mem is not None and mem.current_track_id == raw_track_id:
                    mem.current_track_id = None

            self.track_registry.pop(raw_track_id, None)

    def _prune_stale_fighter_memory(self, frame_index: int) -> None:
        for fighter_id, mem in self.fighter_memory.items():
            if mem.last_seen_frame < 0:
                continue
            if frame_index - mem.last_seen_frame > self.fighter_memory_stale_frames:
                mem.current_track_id = None

    def _update_track_states(
        self,
        frame_index: int,
        detections: list[dict[str, Any]],
    ) -> None:
        current_track_ids: set[int] = set()

        for det in detections:
            raw_track_id = det.get("track_id")
            if raw_track_id is None:
                continue

            raw_track_id = int(raw_track_id)
            current_track_ids.add(raw_track_id)

            if raw_track_id not in self.track_registry:
                self.track_registry[raw_track_id] = TrackState(
                    raw_track_id=raw_track_id,
                    first_seen_frame=frame_index,
                )

            state = self.track_registry[raw_track_id]
            state.last_seen_frame = frame_index
            state.seen_count += 1
            state.active_streak += 1
            state.missed_count = 0

            conf = float(det.get("confidence", 0.0))
            boxing_score = float(det.get("boxing_score", conf))

            if state.seen_count == 1:
                state.avg_confidence = conf
                state.avg_boxing_score = boxing_score
            else:
                prev_count = state.seen_count - 1
                state.avg_confidence = ((state.avg_confidence * prev_count) + conf) / state.seen_count
                state.avg_boxing_score = (
                    (state.avg_boxing_score * prev_count) + boxing_score
                ) / state.seen_count

            state.last_centroid = self._centroid(det)
            state.last_bbox = (
                float(det["x1"]),
                float(det["y1"]),
                float(det["x2"]),
                float(det["y2"]),
            )
            state.last_area = self._bbox_area(det)
            state.last_height = self._bbox_height(det)
            state.last_width = self._bbox_width(det)

        for raw_track_id, state in self.track_registry.items():
            if raw_track_id not in current_track_ids:
                state.missed_count += 1
                state.active_streak = 0

        self._prune_stale_tracks(frame_index)
        self._prune_stale_fighter_memory(frame_index)

    def _estimate_fight_center(
        self,
        detections: list[dict[str, Any]],
    ) -> tuple[float, float] | None:
        known_points: list[tuple[float, float]] = []

        for fighter_id in range(1, self.max_fighters + 1):
            mem = self.fighter_memory[fighter_id]
            if mem.last_centroid is not None and mem.last_seen_frame >= 0:
                known_points.append(mem.last_centroid)

        if known_points:
            avg_x = sum(p[0] for p in known_points) / len(known_points)
            avg_y = sum(p[1] for p in known_points) / len(known_points)
            return avg_x, avg_y

        if not detections:
            return None

        points = [self._centroid(det) for det in detections]
        avg_x = sum(p[0] for p in points) / len(points)
        avg_y = sum(p[1] for p in points) / len(points)
        return avg_x, avg_y

    def _candidate_score(
        self,
        det: dict[str, Any],
        frame_index: int,
        fight_center: tuple[float, float] | None,
        median_area: float,
    ) -> float:
        conf = float(det.get("confidence", 0.0))
        boxing_score = float(det.get("boxing_score", conf))
        raw_track_id = det.get("track_id")
        centroid = self._centroid(det)
        area = self._bbox_area(det)

        score = 0.0

        score += conf * 1.4
        score += boxing_score * 2.6

        if median_area > 0:
            relative_area = area / median_area
            if 0.65 <= relative_area <= 1.75:
                score += 0.55
            elif relative_area < 0.40:
                score -= 0.65
            elif relative_area > 2.60:
                score -= 0.45

        if fight_center is not None:
            dist_to_center = self._distance(centroid, fight_center)
            center_bonus = max(0.0, 1.0 - (dist_to_center / 420.0))
            score += center_bonus * 0.70

        if raw_track_id is not None:
            raw_track_id = int(raw_track_id)
            state = self.track_registry.get(raw_track_id)

            if state is not None:
                score += min(state.seen_count, 90) * 0.035
                score += min(state.active_streak, 20) * 0.08
                score += state.avg_confidence * 0.50
                score += state.avg_boxing_score * 1.05

                if state.missed_count > 0:
                    score -= min(state.missed_count * 0.14, 1.2)

                if state.fighter_id is not None:
                    score += self.preserve_track_bonus

                    mem = self.fighter_memory.get(state.fighter_id)
                    if mem is not None and mem.last_centroid is not None and mem.last_seen_frame >= 0:
                        frame_gap = max(1, frame_index - mem.last_seen_frame)
                        dist = self._distance(centroid, mem.last_centroid)
                        adaptive_limit = self.max_reid_distance + (frame_gap * 7.0)

                        if dist <= adaptive_limit:
                            score += max(0.0, 1.0 - (dist / adaptive_limit)) * 1.55
                        else:
                            score -= 0.9

        # Pequenas penalizações úteis se o detector as fornecer
        if bool(det.get("touches_top", False)):
            score -= 0.35

        center_y_norm = float(det.get("center_y_norm", 0.5))
        if center_y_norm < 0.28:
            score -= 0.35

        return score

    def _select_primary_detections(
        self,
        detections: list[dict[str, Any]],
        frame_index: int,
    ) -> list[dict[str, Any]]:
        if not detections:
            return []

        bootstrap_filtered: list[dict[str, Any]] = []
        for det in detections:
            if (
                float(det.get("confidence", 0.0)) >= self.bootstrap_min_confidence
                and float(det.get("boxing_score", 0.0)) >= self.bootstrap_min_boxing_score
            ):
                bootstrap_filtered.append(det)

        if bootstrap_filtered:
            detections = bootstrap_filtered

        areas = [self._bbox_area(det) for det in detections]
        sorted_areas = sorted(areas)
        median_area = sorted_areas[len(sorted_areas) // 2] if sorted_areas else 0.0

        fight_center = self._estimate_fight_center(detections)

        scored: list[dict[str, Any]] = []
        for det in detections:
            score = self._candidate_score(
                det=det,
                frame_index=frame_index,
                fight_center=fight_center,
                median_area=median_area,
            )
            det_with_score = dict(det)
            det_with_score["_candidate_score"] = float(score)
            scored.append(det_with_score)

        scored.sort(
            key=lambda d: (
                float(d["_candidate_score"]),
                float(d.get("boxing_score", 0.0)),
                float(d.get("confidence", 0.0)),
                self._bbox_area(d),
            ),
            reverse=True,
        )

        selected = scored[: self.max_fighters]

        # bootstrap inicial: ordenar da esquerda para a direita
        no_history = all(self.fighter_memory[fid].last_seen_frame < 0 for fid in self.fighter_memory)
        if no_history:
            selected.sort(key=lambda d: float(d["x1"]))

        return selected

    def _get_available_fighters(self, used_fighters: set[int]) -> set[int]:
        return {
            fighter_id
            for fighter_id in range(1, self.max_fighters + 1)
            if fighter_id not in used_fighters
        }

    def _fighter_det_match_score(
        self,
        fighter_id: int,
        det: dict[str, Any],
        frame_index: int,
    ) -> float:
        mem = self.fighter_memory[fighter_id]
        centroid = self._centroid(det)
        area = self._bbox_area(det)
        height = self._bbox_height(det)
        width = self._bbox_width(det)

        score = float(det.get("boxing_score", 0.0)) * 0.35 + float(det.get("confidence", 0.0)) * 0.15

        raw_track_id = det.get("track_id")
        if raw_track_id is not None and mem.current_track_id is not None:
            if int(raw_track_id) == int(mem.current_track_id):
                score += self.preserve_track_bonus

        if mem.last_centroid is not None and mem.last_seen_frame >= 0:
            frame_gap = max(1, frame_index - mem.last_seen_frame)
            dist = self._distance(centroid, mem.last_centroid)
            adaptive_limit = self.max_reid_distance + (frame_gap * 8.0)

            if dist <= adaptive_limit:
                score += max(0.0, 1.0 - (dist / adaptive_limit)) * self.reid_spatial_bonus
            else:
                score -= 1.2

        if mem.last_area > 0.0:
            area_ratio = self._safe_ratio(area, mem.last_area)
            if area_ratio <= self.max_size_ratio_change:
                score += max(0.0, 1.0 - ((area_ratio - 1.0) / max(0.001, self.max_size_ratio_change - 1.0))) * 0.90
            else:
                score -= 0.85

        if mem.last_height > 0.0:
            height_ratio = self._safe_ratio(height, mem.last_height)
            if height_ratio <= self.max_size_ratio_change:
                score += max(0.0, 1.0 - ((height_ratio - 1.0) / max(0.001, self.max_size_ratio_change - 1.0))) * 0.55
            else:
                score -= 0.55

        if mem.last_width > 0.0:
            width_ratio = self._safe_ratio(width, mem.last_width)
            if width_ratio <= self.max_size_ratio_change:
                score += max(0.0, 1.0 - ((width_ratio - 1.0) / max(0.001, self.max_size_ratio_change - 1.0))) * 0.35
            else:
                score -= 0.35

        if raw_track_id is not None:
            state = self.track_registry.get(int(raw_track_id))
            if state is not None:
                score += min(state.seen_count, 60) * 0.010
                score += min(state.active_streak, 20) * 0.040
                score += state.avg_boxing_score * 0.40

                if state.fighter_id == fighter_id:
                    score += self.track_history_bonus
                elif state.fighter_id is not None and state.fighter_id != fighter_id:
                    score -= 1.6

        return float(score)

    def _assign_fighters(
        self,
        frame_index: int,
        selected_detections: list[dict[str, Any]],
    ) -> list[tuple[int, dict[str, Any]]]:
        if not selected_detections:
            return []

        # Caso inicial sem memória
        no_history = all(self.fighter_memory[fid].last_seen_frame < 0 for fid in self.fighter_memory)
        if no_history:
            ordered = sorted(selected_detections, key=lambda d: float(d["x1"]))
            assigned: list[tuple[int, dict[str, Any]]] = []
            for idx, det in enumerate(ordered, start=1):
                if idx > self.max_fighters:
                    break
                assigned.append((idx, det))
            assigned.sort(key=lambda item: item[0])
            return assigned

        # Monta pares fighter x detecção e resolve greedy
        candidate_pairs: list[tuple[float, int, int]] = []
        for det_index, det in enumerate(selected_detections):
            for fighter_id in range(1, self.max_fighters + 1):
                match_score = self._fighter_det_match_score(
                    fighter_id=fighter_id,
                    det=det,
                    frame_index=frame_index,
                )
                candidate_pairs.append((match_score, fighter_id, det_index))

        candidate_pairs.sort(reverse=True, key=lambda x: x[0])

        used_fighters: set[int] = set()
        used_det_indices: set[int] = set()
        assigned_map: dict[int, int] = {}

        for match_score, fighter_id, det_index in candidate_pairs:
            if fighter_id in used_fighters or det_index in used_det_indices:
                continue
            assigned_map[fighter_id] = det_index
            used_fighters.add(fighter_id)
            used_det_indices.add(det_index)

        assigned: list[tuple[int, dict[str, Any]]] = []
        for fighter_id, det_index in assigned_map.items():
            assigned.append((fighter_id, selected_detections[det_index]))

        assigned.sort(key=lambda item: item[0])
        return assigned

    def _update_fighter_memory_from_assignment(
        self,
        fighter_id: int,
        det: dict[str, Any],
        frame_index: int,
    ) -> None:
        mem = self.fighter_memory[fighter_id]
        raw_track_id = det.get("track_id")

        mem.last_centroid = self._centroid(det)
        mem.last_bbox = (
            float(det["x1"]),
            float(det["y1"]),
            float(det["x2"]),
            float(det["y2"]),
        )
        mem.last_area = self._bbox_area(det)
        mem.last_height = self._bbox_height(det)
        mem.last_width = self._bbox_width(det)
        mem.last_seen_frame = frame_index
        mem.current_track_id = None if raw_track_id is None else int(raw_track_id)

        if raw_track_id is not None:
            raw_track_id = int(raw_track_id)
            state = self.track_registry.get(raw_track_id)
            if state is not None:
                state.fighter_id = fighter_id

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

        Campos extras úteis:
        - boxing_score
        - candidate_score
        """
        if not detections:
            self._prune_stale_tracks(frame_index)
            self._prune_stale_fighter_memory(frame_index)
            return []

        self._update_track_states(frame_index, detections)

        selected_detections = self._select_primary_detections(
            detections=detections,
            frame_index=frame_index,
        )
        if not selected_detections:
            return []

        assignments = self._assign_fighters(
            frame_index=frame_index,
            selected_detections=selected_detections,
        )
        if not assignments:
            return []

        rows: list[dict[str, Any]] = []

        for fighter_id, det in assignments:
            self._update_fighter_memory_from_assignment(
                fighter_id=fighter_id,
                det=det,
                frame_index=frame_index,
            )

            raw_track_id = det.get("track_id")

            rows.append(
                {
                    "frame": int(frame_index),
                    "fighter_id": int(fighter_id),
                    "track_id": None if raw_track_id is None else int(raw_track_id),
                    "x1": int(round(float(det["x1"]))),
                    "y1": int(round(float(det["y1"]))),
                    "x2": int(round(float(det["x2"]))),
                    "y2": int(round(float(det["y2"]))),
                    "confidence": float(det.get("confidence", 0.0)),
                    "class_id": int(det.get("class_id", 0)),
                    "boxing_score": float(det.get("boxing_score", 0.0)),
                    "candidate_score": float(det.get("_candidate_score", det.get("boxing_score", 0.0))),
                }
            )

        rows.sort(key=lambda r: r["fighter_id"])
        return rows