from __future__ import annotations

from typing import Any

import cv2
import mediapipe as mp
import numpy as np


class FighterPoseEstimator:
    """
    Estimador de pose por crop usando MediaPipe Pose, refinado para boxe.

    Melhorias principais desta versão:
    - crop mais largo e mais alto para preservar punhos, cotovelos e cabeça;
    - crop quase quadrado, mais estável para o MediaPipe;
    - suavização temporal da bbox;
    - upscale automático do crop antes da inferência;
    - rejeição de landmarks absurdamente fora da região útil;
    - fallback curto usando cache do próprio lutador;
    - desenho mais seletivo do skeleton.
    """

    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        static_image_mode: bool = False,
        smooth_landmarks: bool = True,
        bbox_expand_x: float = 0.36,
        bbox_expand_top: float = 0.24,
        bbox_expand_bottom: float = 0.24,
        bbox_expand_min_px: float = 18.0,
        square_crop_scale_x: float = 1.45,
        square_crop_scale_y: float = 1.18,
        bbox_smoothing_alpha: float = 0.70,
        landmark_smoothing_alpha: float = 0.58,
        weak_landmark_alpha: float = 0.22,
        very_weak_landmark_alpha: float = 0.14,
        min_landmark_visibility: float = 0.35,
        strong_visibility_threshold: float = 0.60,
        draw_min_visibility: float = 0.22,
        cache_hold_frames: int = 2,
        max_outside_crop_ratio: float = 0.18,
        min_crop_side_for_pose: int = 320,
        max_crop_side_for_pose: int = 512,
        crop_interp: int = cv2.INTER_CUBIC,
    ) -> None:
        self.mp_pose = mp.solutions.pose
        self.pose_connections = self.mp_pose.POSE_CONNECTIONS

        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            smooth_landmarks=smooth_landmarks,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self.landmark_names = [lm.name.lower() for lm in self.mp_pose.PoseLandmark]

        # Crop / bbox
        self.bbox_expand_x = float(bbox_expand_x)
        self.bbox_expand_top = float(bbox_expand_top)
        self.bbox_expand_bottom = float(bbox_expand_bottom)
        self.bbox_expand_min_px = float(bbox_expand_min_px)
        self.square_crop_scale_x = float(square_crop_scale_x)
        self.square_crop_scale_y = float(square_crop_scale_y)
        self.bbox_smoothing_alpha = float(bbox_smoothing_alpha)

        # Landmarks
        self.landmark_smoothing_alpha = float(landmark_smoothing_alpha)
        self.weak_landmark_alpha = float(weak_landmark_alpha)
        self.very_weak_landmark_alpha = float(very_weak_landmark_alpha)
        self.min_landmark_visibility = float(min_landmark_visibility)
        self.strong_visibility_threshold = float(strong_visibility_threshold)
        self.draw_min_visibility = float(draw_min_visibility)

        # Cache / fallback
        self.cache_hold_frames = int(cache_hold_frames)
        self.max_outside_crop_ratio = float(max_outside_crop_ratio)

        # Resize do crop
        self.min_crop_side_for_pose = int(min_crop_side_for_pose)
        self.max_crop_side_for_pose = int(max_crop_side_for_pose)
        self.crop_interp = int(crop_interp)

        # Cache por lutador
        self.fighter_bbox_cache: dict[int, tuple[float, float, float, float]] = {}
        self.landmark_cache: dict[int, dict[int, dict[str, float]]] = {}

    @staticmethod
    def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    @staticmethod
    def _clip_box(
        frame: np.ndarray,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> tuple[int, int, int, int] | None:
        height, width = frame.shape[:2]

        x1_i = max(0, int(round(x1)))
        y1_i = max(0, int(round(y1)))
        x2_i = min(width - 1, int(round(x2)))
        y2_i = min(height - 1, int(round(y2)))

        if x2_i <= x1_i or y2_i <= y1_i:
            return None

        return x1_i, y1_i, x2_i, y2_i

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return float(max(low, min(value, high)))

    def _get_body_scale_from_bbox(self, bbox: tuple[float, float, float, float]) -> float:
        x1, y1, x2, y2 = bbox
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)
        return float(max(width, height))

    def _smooth_bbox(
        self,
        fighter_id: int,
        bbox: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        """
        Suaviza bbox para reduzir jitter do crop.
        """
        prev = self.fighter_bbox_cache.get(fighter_id)
        if prev is None:
            self.fighter_bbox_cache[fighter_id] = bbox
            return bbox

        alpha = self.bbox_smoothing_alpha
        smoothed = (
            (alpha * bbox[0]) + ((1.0 - alpha) * prev[0]),
            (alpha * bbox[1]) + ((1.0 - alpha) * prev[1]),
            (alpha * bbox[2]) + ((1.0 - alpha) * prev[2]),
            (alpha * bbox[3]) + ((1.0 - alpha) * prev[3]),
        )
        self.fighter_bbox_cache[fighter_id] = smoothed
        return smoothed

    def _expand_bbox(
        self,
        bbox: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        """
        Expande a bbox para preservar melhor braços, cabeça e tronco.
        """
        x1, y1, x2, y2 = bbox
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)

        expand_x = max(width * self.bbox_expand_x, self.bbox_expand_min_px)
        expand_top = max(height * self.bbox_expand_top, self.bbox_expand_min_px * 0.9)
        expand_bottom = max(height * self.bbox_expand_bottom, self.bbox_expand_min_px * 0.9)

        return (
            x1 - expand_x,
            y1 - expand_top,
            x2 + expand_x,
            y2 + expand_bottom,
        )

    def _make_box_more_square(
        self,
        bbox: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        """
        Ajusta a bbox expandida para um ROI mais estável, quase quadrado.
        Isso ajuda bastante o pose model em cenário de luta.
        """
        x1, y1, x2, y2 = bbox
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        target_side = max(width * self.square_crop_scale_x, height * self.square_crop_scale_y)
        half_side = target_side / 2.0

        return (
            cx - half_side,
            cy - half_side,
            cx + half_side,
            cy + half_side,
        )

    def _resize_crop_for_pose(
        self,
        crop_bgr: np.ndarray,
    ) -> tuple[np.ndarray, float, float]:
        """
        Redimensiona o crop para uma resolução mais amigável ao MediaPipe.
        Retorna:
        - crop_rgb redimensionado
        - scale_x (novo_w / crop_w_original)
        - scale_y (novo_h / crop_h_original)
        """
        crop_h, crop_w = crop_bgr.shape[:2]

        if crop_h <= 0 or crop_w <= 0:
            return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), 1.0, 1.0

        max_side = max(crop_w, crop_h)
        min_side_target = max(64, self.min_crop_side_for_pose)
        max_side_target = max(min_side_target, self.max_crop_side_for_pose)

        if max_side < min_side_target:
            scale = min_side_target / max_side
        elif max_side > max_side_target:
            scale = max_side_target / max_side
        else:
            scale = 1.0

        if abs(scale - 1.0) < 1e-6:
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            return crop_rgb, 1.0, 1.0

        new_w = max(24, int(round(crop_w * scale)))
        new_h = max(24, int(round(crop_h * scale)))

        resized = cv2.resize(
            crop_bgr,
            (new_w, new_h),
            interpolation=self.crop_interp,
        )
        resized_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return resized_rgb, (new_w / crop_w), (new_h / crop_h)

    def _max_jump_for_landmark(self, landmark_id: int, body_scale: float) -> float:
        """
        Tolerância de salto por tipo de ponto.
        """
        body_scale = max(60.0, float(body_scale))

        # wrists
        if landmark_id in (15, 16):
            return body_scale * 0.60

        # elbows
        if landmark_id in (13, 14):
            return body_scale * 0.45

        # shoulders / hips
        if landmark_id in (11, 12, 23, 24):
            return body_scale * 0.34

        # knees
        if landmark_id in (25, 26):
            return body_scale * 0.40

        # ankles
        if landmark_id in (27, 28):
            return body_scale * 0.44

        # face / head
        if landmark_id in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
            return body_scale * 0.26

        return body_scale * 0.36

    def _choose_alpha(
        self,
        landmark_id: int,
        visibility: float,
        prev_visibility: float,
        dist: float,
        max_jump: float,
    ) -> float:
        """
        Define quanta suavização aplicar.
        """
        vis = float(visibility)
        prev_vis = float(prev_visibility)

        is_face = landmark_id in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
        is_wrist = landmark_id in (15, 16)

        if vis < 0.20:
            alpha = self.very_weak_landmark_alpha
        elif vis < self.min_landmark_visibility:
            alpha = self.weak_landmark_alpha
        elif vis < self.strong_visibility_threshold:
            alpha = min(0.42, self.landmark_smoothing_alpha)
        else:
            alpha = self.landmark_smoothing_alpha

        if is_face:
            alpha = min(alpha, 0.38)

        if is_wrist and vis >= self.strong_visibility_threshold:
            alpha = max(alpha, 0.64)

        if dist > max_jump and vis < 0.80:
            alpha = min(alpha, 0.16)

        if prev_vis < self.min_landmark_visibility and vis < self.strong_visibility_threshold:
            alpha = min(alpha, 0.18)

        return float(alpha)

    def _should_reject_landmark(
        self,
        landmark_id: int,
        global_x: float,
        global_y: float,
        crop_x1: int,
        crop_y1: int,
        crop_x2: int,
        crop_y2: int,
        visibility: float,
        body_scale: float,
    ) -> bool:
        """
        Rejeita pontos absurdamente fora da região do lutador.
        """
        crop_w = max(1.0, float(crop_x2 - crop_x1))
        crop_h = max(1.0, float(crop_y2 - crop_y1))

        margin_x = max(crop_w * self.max_outside_crop_ratio, body_scale * 0.08)
        margin_y = max(crop_h * self.max_outside_crop_ratio, body_scale * 0.08)

        min_x = crop_x1 - margin_x
        max_x = crop_x2 + margin_x
        min_y = crop_y1 - margin_y
        max_y = crop_y2 + margin_y

        is_face = landmark_id in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)

        if visibility < 0.25 and (
            global_x < min_x or global_x > max_x or global_y < min_y or global_y > max_y
        ):
            return True

        if is_face and visibility < 0.30 and global_y > (crop_y2 + body_scale * 0.10):
            return True

        return False

    def _smooth_landmark(
        self,
        fighter_id: int,
        landmark_id: int,
        x: float,
        y: float,
        z: float,
        visibility: float,
        frame_index: int,
        body_scale: float,
    ) -> tuple[float, float, float, float]:
        """
        Suaviza um landmark com base no histórico do mesmo lutador.
        """
        fighter_cache = self.landmark_cache.setdefault(fighter_id, {})
        prev = fighter_cache.get(landmark_id)

        if prev is None:
            fighter_cache[landmark_id] = {
                "x": float(x),
                "y": float(y),
                "z": float(z),
                "visibility": float(visibility),
                "frame": float(frame_index),
            }
            return float(x), float(y), float(z), float(visibility)

        prev_x = float(prev["x"])
        prev_y = float(prev["y"])
        prev_z = float(prev["z"])
        prev_visibility = float(prev["visibility"])
        prev_frame = int(prev["frame"])

        frame_gap = max(1, frame_index - prev_frame)
        dist = self._distance((x, y), (prev_x, prev_y))
        max_jump = self._max_jump_for_landmark(landmark_id, body_scale) + (frame_gap * 8.0)

        alpha = self._choose_alpha(
            landmark_id=landmark_id,
            visibility=visibility,
            prev_visibility=prev_visibility,
            dist=dist,
            max_jump=max_jump,
        )

        smoothed_x = (alpha * x) + ((1.0 - alpha) * prev_x)
        smoothed_y = (alpha * y) + ((1.0 - alpha) * prev_y)
        smoothed_z = (alpha * z) + ((1.0 - alpha) * prev_z)
        smoothed_visibility = (0.62 * float(visibility)) + (0.38 * prev_visibility)

        fighter_cache[landmark_id] = {
            "x": float(smoothed_x),
            "y": float(smoothed_y),
            "z": float(smoothed_z),
            "visibility": float(smoothed_visibility),
            "frame": float(frame_index),
        }

        return (
            float(smoothed_x),
            float(smoothed_y),
            float(smoothed_z),
            float(smoothed_visibility),
        )

    def _get_cached_landmarks_for_short_gap(
        self,
        fighter_id: int,
        track_id: Any,
        frame_index: int,
    ) -> list[dict[str, Any]]:
        """
        Reaproveita landmarks recentes por poucos frames quando a pose falha.
        """
        fighter_cache = self.landmark_cache.get(fighter_id)
        if not fighter_cache:
            return []

        rows: list[dict[str, Any]] = []

        for landmark_id, state in fighter_cache.items():
            last_frame = int(state["frame"])
            frame_gap = frame_index - last_frame

            if frame_gap < 0 or frame_gap > self.cache_hold_frames:
                continue

            decay = max(0.0, 1.0 - (0.35 * frame_gap))
            decayed_visibility = float(state["visibility"]) * decay

            rows.append(
                {
                    "fighter_id": int(fighter_id),
                    "track_id": track_id,
                    "landmark_id": int(landmark_id),
                    "landmark_name": self.landmark_names[landmark_id],
                    "x": float(state["x"]),
                    "y": float(state["y"]),
                    "z": float(state["z"]),
                    "visibility": float(decayed_visibility),
                }
            )

        return rows

    def estimate_from_bbox(
        self,
        frame: np.ndarray,
        bbox_row: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """
        Retorna landmarks globais do frame a partir da bbox do lutador.
        """
        fighter_id = int(bbox_row["fighter_id"])
        track_id = bbox_row.get("track_id")
        frame_index = int(bbox_row.get("frame", -1))

        raw_bbox = (
            float(bbox_row["x1"]),
            float(bbox_row["y1"]),
            float(bbox_row["x2"]),
            float(bbox_row["y2"]),
        )

        # 1) suaviza bbox crua
        smoothed_bbox = self._smooth_bbox(fighter_id=fighter_id, bbox=raw_bbox)

        # 2) expande bbox
        expanded_bbox = self._expand_bbox(smoothed_bbox)

        # 3) força ROI quase quadrado
        pose_bbox = self._make_box_more_square(expanded_bbox)

        clipped = self._clip_box(
            frame=frame,
            x1=pose_bbox[0],
            y1=pose_bbox[1],
            x2=pose_bbox[2],
            y2=pose_bbox[3],
        )

        if clipped is None:
            return self._get_cached_landmarks_for_short_gap(
                fighter_id=fighter_id,
                track_id=track_id,
                frame_index=frame_index,
            )

        x1, y1, x2, y2 = clipped
        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return self._get_cached_landmarks_for_short_gap(
                fighter_id=fighter_id,
                track_id=track_id,
                frame_index=frame_index,
            )

        crop_height, crop_width = crop.shape[:2]
        if crop_height < 24 or crop_width < 24:
            return self._get_cached_landmarks_for_short_gap(
                fighter_id=fighter_id,
                track_id=track_id,
                frame_index=frame_index,
            )

        body_scale = self._get_body_scale_from_bbox((x1, y1, x2, y2))

        crop_rgb, scale_x, scale_y = self._resize_crop_for_pose(crop)
        resized_h, resized_w = crop_rgb.shape[:2]

        result = self.pose.process(crop_rgb)

        if not result.pose_landmarks:
            return self._get_cached_landmarks_for_short_gap(
                fighter_id=fighter_id,
                track_id=track_id,
                frame_index=frame_index,
            )

        frame_height, frame_width = frame.shape[:2]
        rows: list[dict[str, Any]] = []

        cached_rows = self._get_cached_landmarks_for_short_gap(
            fighter_id=fighter_id,
            track_id=track_id,
            frame_index=frame_index,
        )
        cached_by_id = {int(r["landmark_id"]): r for r in cached_rows}

        for landmark_id, landmark in enumerate(result.pose_landmarks.landmark):
            # coordenadas no crop original, mesmo após resize
            local_x = (float(landmark.x) * resized_w) / max(scale_x, 1e-6)
            local_y = (float(landmark.y) * resized_h) / max(scale_y, 1e-6)

            global_x = x1 + local_x
            global_y = y1 + local_y

            global_x = self._clamp(global_x, 0.0, frame_width - 1.0)
            global_y = self._clamp(global_y, 0.0, frame_height - 1.0)

            visibility = float(landmark.visibility)

            if self._should_reject_landmark(
                landmark_id=landmark_id,
                global_x=global_x,
                global_y=global_y,
                crop_x1=x1,
                crop_y1=y1,
                crop_x2=x2,
                crop_y2=y2,
                visibility=visibility,
                body_scale=body_scale,
            ):
                cached = cached_by_id.get(landmark_id)
                if cached is not None:
                    rows.append(cached)
                    continue

            smoothed_x, smoothed_y, smoothed_z, smoothed_visibility = self._smooth_landmark(
                fighter_id=fighter_id,
                landmark_id=landmark_id,
                x=float(global_x),
                y=float(global_y),
                z=float(landmark.z),
                visibility=visibility,
                frame_index=frame_index,
                body_scale=body_scale,
            )

            rows.append(
                {
                    "fighter_id": int(fighter_id),
                    "track_id": track_id,
                    "landmark_id": int(landmark_id),
                    "landmark_name": self.landmark_names[landmark_id],
                    "x": float(smoothed_x),
                    "y": float(smoothed_y),
                    "z": float(smoothed_z),
                    "visibility": float(smoothed_visibility),
                }
            )

        return rows

    def draw_landmarks_on_frame(
        self,
        frame: np.ndarray,
        landmark_rows: list[dict[str, Any]],
        fighter_id: int,
    ) -> None:
        """
        Desenha landmarks e conexões do lutador no frame global.
        """
        if not landmark_rows:
            return

        fighter_colors = {
            1: (255, 0, 0),   # azul (BGR)
            2: (0, 0, 255),   # vermelho
        }
        color = fighter_colors.get(fighter_id, (0, 255, 255))

        points_by_id: dict[int, tuple[int, int]] = {}
        vis_by_id: dict[int, float] = {}

        for row in landmark_rows:
            landmark_id = int(row["landmark_id"])
            visibility = float(row["visibility"])
            x = int(round(float(row["x"])))
            y = int(round(float(row["y"])))

            points_by_id[landmark_id] = (x, y)
            vis_by_id[landmark_id] = visibility

        for start_idx, end_idx in self.pose_connections:
            if start_idx not in points_by_id or end_idx not in points_by_id:
                continue

            start_vis = vis_by_id.get(start_idx, 0.0)
            end_vis = vis_by_id.get(end_idx, 0.0)

            if start_vis < self.min_landmark_visibility or end_vis < self.min_landmark_visibility:
                continue

            thickness = 2
            if start_idx in (15, 16) or end_idx in (15, 16):
                thickness = 3

            cv2.line(
                frame,
                points_by_id[start_idx],
                points_by_id[end_idx],
                color,
                thickness,
                cv2.LINE_AA,
            )

        for landmark_id, (x, y) in points_by_id.items():
            visibility = vis_by_id.get(landmark_id, 0.0)

            if visibility < self.draw_min_visibility:
                continue

            radius = 4
            if landmark_id in (0, 15, 16):
                radius = 5

            if visibility >= self.strong_visibility_threshold:
                cv2.circle(frame, (x, y), radius, color, -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (x, y), radius, color, 1, cv2.LINE_AA)

    def close(self) -> None:
        self.pose.close()