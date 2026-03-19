from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class HeuristicConfig:
    fps: float = 30.0

    # Agrupamento de frames em eventos
    max_frame_gap: int = 2

    # Qualidade mínima geral
    min_mean_visibility: float = 0.35

    # Limites mínimos absolutos
    min_jab_speed_px: float = 22.0
    min_slip_lateral_px: float = 10.0
    min_duck_vertical_px: float = 12.0

    # Faixas plausíveis biomecânicas
    min_plausible_elbow_angle_deg: float = 15.0
    max_plausible_elbow_angle_deg: float = 178.0

    # Menos rígido que antes, porque o cotovelo ainda vem com ruído
    min_jab_elbow_angle_deg: float = 78.0
    max_jab_elbow_angle_deg: float = 178.0

    min_plausible_knee_angle_deg: float = 45.0
    max_plausible_knee_angle_deg: float = 178.0
    max_duck_knee_angle_deg: float = 165.0

    # Persistência mínima por evento
    min_frames_jab: int = 1
    min_frames_slip: int = 1
    min_frames_duck: int = 1

    # Distâncias plausíveis adicionais
    max_head_vertical_px_hard: float = 120.0
    max_torso_vertical_px_hard: float = 220.0

    # Scores mínimos para manter frame-level candidato
    min_jab_score_keep: float = 0.50
    min_slip_score_keep: float = 0.48
    min_duck_score_keep: float = 0.45

    # Regras extras de conflito
    jab_blocks_slip_score: float = 0.60
    jab_blocks_duck_score: float = 0.72


class BoxingHeuristicDetector:
    """
    Heurísticas refinadas para eventos de boxe.

    Eventos:
    - jab
    - slip
    - duck

    Esta versão:
    - usa thresholds dinâmicos por lutador;
    - prioriza active_side / active_wrist_speed / active_arm_extension;
    - depende menos de cotovelo perfeito para jab;
    - exige mais aproximação real à cabeça do oponente;
    - filtra glitches de pose com mais rigor;
    - reduz conflito entre eventos simultâneos.
    """

    REQUIRED_COLUMNS = {
        "frame",
        "fighter_id",
        "left_wrist_speed_px",
        "right_wrist_speed_px",
        "head_lateral_movement_px",
        "head_vertical_movement_px",
        "left_elbow_angle_deg",
        "right_elbow_angle_deg",
        "left_arm_extension_px",
        "right_arm_extension_px",
        "distance_between_fighters_px",
        "left_wrist_to_opponent_head_px",
        "right_wrist_to_opponent_head_px",
        "left_knee_angle_deg",
        "right_knee_angle_deg",
        "shoulder_width_px",
        "hip_width_px",
        "torso_vertical_movement_px",
        "head_to_torso_dx",
        "mean_visibility",
        "pose_quality_flag",
    }

    OPTIONAL_COLUMNS = {
        "body_scale_px",
        "active_side",
        "active_wrist_speed_px",
        "active_elbow_angle_deg",
        "active_arm_extension_px",
        "active_wrist_to_opponent_head_px",
        "max_wrist_speed_px",
        "max_arm_extension_px",
        "min_knee_angle_deg",
        "max_elbow_angle_deg",
        "min_wrist_to_opponent_head_px",
        "abs_head_to_torso_dx",
        "head_dy_px",
        "torso_dy_px",
        "head_dx_px",
        "torso_dx_px",
        "active_wrist_speed_px_w5_mean",
        "head_vertical_movement_px_w5_mean",
        "head_lateral_movement_px_w5_mean",
        "torso_vertical_movement_px_w5_mean",
        "min_wrist_to_opponent_head_px_w5_mean",
        "active_wrist_to_opponent_head_px_w5_mean",
    }

    def __init__(self, config: HeuristicConfig | None = None) -> None:
        self.config = config or HeuristicConfig()

    # ============================================================
    # API pública
    # ============================================================

    def detect_events(
        self,
        features_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        frame_level_df = self.detect_frame_level(features_df)
        events_df = self.build_events(frame_level_df)
        return frame_level_df, events_df

    def detect_frame_level(self, features_df: pd.DataFrame) -> pd.DataFrame:
        self._validate_features_df(features_df)

        if features_df.empty:
            return pd.DataFrame()

        base = features_df.copy()
        base = base.sort_values(["fighter_id", "frame"]).reset_index(drop=True)
        base = self._add_helper_columns(base)

        pieces: list[pd.DataFrame] = []
        for fighter_id, group in base.groupby("fighter_id", sort=True):
            annotated = self._annotate_fighter_group(int(fighter_id), group.copy())
            pieces.append(annotated)

        result = (
            pd.concat(pieces, ignore_index=True)
            .sort_values(["frame", "fighter_id"])
            .reset_index(drop=True)
        )
        return result

    def build_events(self, frame_level_df: pd.DataFrame) -> pd.DataFrame:
        if frame_level_df.empty:
            return pd.DataFrame(
                columns=[
                    "fighter_id",
                    "event_type",
                    "start_frame",
                    "end_frame",
                    "peak_frame",
                    "start_time_s",
                    "end_time_s",
                    "duration_frames",
                    "duration_s",
                    "score_max",
                    "score_mean",
                    "confidence",
                    "notes",
                ]
            )

        events: list[dict[str, Any]] = []

        event_specs = [
            ("jab", "jab_candidate", "jab_score"),
            ("slip", "slip_candidate", "slip_score"),
            ("duck", "duck_candidate", "duck_score"),
        ]

        for fighter_id, group in frame_level_df.groupby("fighter_id", sort=True):
            group = group.sort_values("frame").reset_index(drop=True)

            for event_type, flag_col, score_col in event_specs:
                candidate_rows = group[group[flag_col] == True].copy()
                if candidate_rows.empty:
                    continue

                candidate_rows = candidate_rows.sort_values("frame").reset_index(drop=True)
                grouped_events = self._group_candidate_rows(
                    candidate_rows=candidate_rows,
                    fighter_id=int(fighter_id),
                    event_type=event_type,
                    score_col=score_col,
                )
                events.extend(grouped_events)

        events_df = pd.DataFrame(events)

        if events_df.empty:
            return pd.DataFrame(
                columns=[
                    "fighter_id",
                    "event_type",
                    "start_frame",
                    "end_frame",
                    "peak_frame",
                    "start_time_s",
                    "end_time_s",
                    "duration_frames",
                    "duration_s",
                    "score_max",
                    "score_mean",
                    "confidence",
                    "notes",
                ]
            )

        events_df = (
            events_df.sort_values(["start_frame", "fighter_id", "event_type"])
            .reset_index(drop=True)
        )
        return events_df

    # ============================================================
    # Validação
    # ============================================================

    def _validate_features_df(self, df: pd.DataFrame) -> None:
        missing = self.REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Features DataFrame sem colunas obrigatórias: {sorted(missing)}")

    # ============================================================
    # Helpers gerais
    # ============================================================

    def _add_helper_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        for col in self.OPTIONAL_COLUMNS:
            if col not in out.columns:
                out[col] = np.nan

        out["max_wrist_speed_px"] = out[
            ["left_wrist_speed_px", "right_wrist_speed_px"]
        ].max(axis=1, skipna=True)

        out["min_wrist_to_opponent_head_px"] = out[
            ["left_wrist_to_opponent_head_px", "right_wrist_to_opponent_head_px"]
        ].min(axis=1, skipna=True)

        out["max_arm_extension_px"] = out[
            ["left_arm_extension_px", "right_arm_extension_px"]
        ].max(axis=1, skipna=True)

        out["min_knee_angle_deg"] = out[
            ["left_knee_angle_deg", "right_knee_angle_deg"]
        ].min(axis=1, skipna=True)

        out["max_elbow_angle_deg"] = out[
            ["left_elbow_angle_deg", "right_elbow_angle_deg"]
        ].max(axis=1, skipna=True)

        left_is_active = out["left_wrist_speed_px"].fillna(-np.inf) >= out[
            "right_wrist_speed_px"
        ].fillna(-np.inf)

        out["active_side"] = np.where(
            out["active_side"].notna(),
            out["active_side"],
            np.where(left_is_active, "left", "right"),
        )

        out["active_wrist_speed_px"] = np.where(
            out["active_wrist_speed_px"].notna(),
            out["active_wrist_speed_px"],
            np.where(left_is_active, out["left_wrist_speed_px"], out["right_wrist_speed_px"]),
        )

        out["active_elbow_angle_deg"] = np.where(
            out["active_elbow_angle_deg"].notna(),
            out["active_elbow_angle_deg"],
            np.where(left_is_active, out["left_elbow_angle_deg"], out["right_elbow_angle_deg"]),
        )

        out["active_arm_extension_px"] = np.where(
            out["active_arm_extension_px"].notna(),
            out["active_arm_extension_px"],
            np.where(left_is_active, out["left_arm_extension_px"], out["right_arm_extension_px"]),
        )

        out["active_wrist_to_opponent_head_px"] = np.where(
            out["active_wrist_to_opponent_head_px"].notna(),
            out["active_wrist_to_opponent_head_px"],
            np.where(
                left_is_active,
                out["left_wrist_to_opponent_head_px"],
                out["right_wrist_to_opponent_head_px"],
            ),
        )

        out["abs_head_to_torso_dx"] = np.where(
            out["abs_head_to_torso_dx"].notna(),
            out["abs_head_to_torso_dx"],
            out["head_to_torso_dx"].abs(),
        )

        out["body_scale_px"] = np.where(
            out["body_scale_px"].notna(),
            out["body_scale_px"],
            out[["shoulder_width_px", "hip_width_px"]].mean(axis=1, skipna=True),
        )

        return out

    def _safe_quantile(self, series: pd.Series, q: float, fallback: float) -> float:
        s = pd.to_numeric(series, errors="coerce").dropna()
        if s.empty:
            return float(fallback)
        return float(s.quantile(q))

    def _positive_quantile(self, series: pd.Series, q: float, fallback: float) -> float:
        s = pd.to_numeric(series, errors="coerce")
        s = s[(~s.isna()) & (s > 0)]
        if s.empty:
            return float(fallback)
        return float(s.quantile(q))

    def _visibility_ok(self, mean_visibility: float) -> bool:
        return (not pd.isna(mean_visibility)) and (
            float(mean_visibility) >= self.config.min_mean_visibility
        )

    def _confidence_bonus(self, pose_quality_flag: Any) -> float:
        if pose_quality_flag == "alta":
            return 1.00
        if pose_quality_flag == "media":
            return 0.92
        if pose_quality_flag == "baixa":
            return 0.78
        return 0.60

    def _bounded_linear(self, value: float, low: float, high: float) -> float:
        if pd.isna(value) or pd.isna(low) or pd.isna(high) or high <= low:
            return 0.0
        if value <= low:
            return 0.0
        if value >= high:
            return 1.0
        return float((value - low) / (high - low))

    def _bounded_inverse(self, value: float, good: float, bad: float) -> float:
        """
        Score alto para valores menores.
        """
        if pd.isna(value) or pd.isna(good) or pd.isna(bad) or bad <= good:
            return 0.0
        if value <= good:
            return 1.0
        if value >= bad:
            return 0.0
        return float((bad - value) / (bad - good))

    def _within_range(self, value: float, low: float, high: float) -> bool:
        if pd.isna(value):
            return False
        return float(low) <= float(value) <= float(high)

    def _score_to_confidence(self, score: float) -> str:
        if score >= 0.82:
            return "alta"
        if score >= 0.63:
            return "media"
        return "baixa"

    def _prefer_window_mean(self, row: pd.Series, base_col: str, window_col: str) -> float:
        value = row.get(window_col, np.nan)
        if pd.notna(value):
            return float(value)
        base_val = row.get(base_col, np.nan)
        return float(base_val) if pd.notna(base_val) else np.nan

    # ============================================================
    # Thresholds dinâmicos
    # ============================================================

    def _compute_dynamic_thresholds(self, group: pd.DataFrame) -> dict[str, float]:
        body_scale = self._positive_quantile(group["body_scale_px"], 0.50, 80.0)
        if pd.isna(body_scale) or body_scale <= 0:
            body_scale = np.nanmedian(
                pd.concat(
                    [
                        group["shoulder_width_px"],
                        group["hip_width_px"],
                    ],
                    ignore_index=True,
                )
            )
            if pd.isna(body_scale) or body_scale <= 0:
                body_scale = 80.0

        jab_speed = max(
            self.config.min_jab_speed_px,
            self._safe_quantile(group["active_wrist_speed_px"], 0.82, self.config.min_jab_speed_px),
            body_scale * 0.22,
        )

        jab_extension = max(
            body_scale * 0.72,
            self._positive_quantile(group["active_arm_extension_px"], 0.60, body_scale * 0.72),
        )

        jab_head_dist = min(
            body_scale * 3.05,
            self._positive_quantile(
                group["active_wrist_to_opponent_head_px"],
                0.32,
                body_scale * 2.20,
            ),
        )
        jab_head_dist = max(jab_head_dist, body_scale * 1.05)

        jab_fighter_distance = max(
            body_scale * 1.45,
            min(
                body_scale * 3.45,
                self._positive_quantile(
                    group["distance_between_fighters_px"],
                    0.48,
                    body_scale * 2.45,
                ),
            ),
        )

        slip_lateral = max(
            self.config.min_slip_lateral_px,
            self._safe_quantile(group["head_lateral_movement_px"], 0.86, self.config.min_slip_lateral_px),
            body_scale * 0.14,
        )

        slip_vertical_max = max(
            5.0,
            min(
                body_scale * 0.15,
                self._safe_quantile(group["head_vertical_movement_px"], 0.46, 8.0),
            ),
        )

        slip_head_offset = max(
            body_scale * 0.14,
            self._safe_quantile(group["abs_head_to_torso_dx"], 0.72, body_scale * 0.14),
        )

        duck_vertical = max(
            self.config.min_duck_vertical_px,
            self._safe_quantile(group["head_vertical_movement_px"], 0.82, self.config.min_duck_vertical_px),
            body_scale * 0.16,
        )

        duck_torso_vertical = max(
            7.0,
            self._safe_quantile(group["torso_vertical_movement_px"], 0.78, 8.0),
            body_scale * 0.10,
        )

        low_wrist_speed = max(
            10.0,
            min(
                self._safe_quantile(group["max_wrist_speed_px"], 0.40, 14.0),
                jab_speed * 0.40,
            ),
        )

        duck_knee_angle = min(
            self.config.max_duck_knee_angle_deg,
            self._safe_quantile(group["min_knee_angle_deg"], 0.50, self.config.max_duck_knee_angle_deg),
        )

        max_plausible_head_vertical = min(
            self.config.max_head_vertical_px_hard,
            max(body_scale * 1.05, duck_vertical * 2.80),
        )

        max_plausible_torso_vertical = min(
            self.config.max_torso_vertical_px_hard,
            max(body_scale * 1.90, duck_torso_vertical * 3.20),
        )

        return {
            "body_scale": float(body_scale),
            "jab_speed": float(jab_speed),
            "jab_extension": float(jab_extension),
            "jab_head_dist": float(jab_head_dist),
            "jab_fighter_distance": float(jab_fighter_distance),
            "slip_lateral": float(slip_lateral),
            "slip_vertical_max": float(slip_vertical_max),
            "slip_head_offset": float(slip_head_offset),
            "duck_vertical": float(duck_vertical),
            "duck_torso_vertical": float(duck_torso_vertical),
            "low_wrist_speed": float(low_wrist_speed),
            "duck_knee_angle": float(duck_knee_angle),
            "max_plausible_head_vertical": float(max_plausible_head_vertical),
            "max_plausible_torso_vertical": float(max_plausible_torso_vertical),
        }

    # ============================================================
    # Regras por lutador
    # ============================================================

    def _annotate_fighter_group(self, fighter_id: int, group: pd.DataFrame) -> pd.DataFrame:
        out = group.copy()
        thresholds = self._compute_dynamic_thresholds(out)

        for key, value in thresholds.items():
            out[f"thr_{key}"] = float(value)

        # séries suavizadas opcionais
        out["active_wrist_speed_for_rules"] = out.apply(
            lambda r: self._prefer_window_mean(
                r,
                "active_wrist_speed_px",
                "active_wrist_speed_px_w5_mean",
            ),
            axis=1,
        )

        out["head_vertical_for_rules"] = out.apply(
            lambda r: self._prefer_window_mean(
                r,
                "head_vertical_movement_px",
                "head_vertical_movement_px_w5_mean",
            ),
            axis=1,
        )

        out["head_lateral_for_rules"] = out.apply(
            lambda r: self._prefer_window_mean(
                r,
                "head_lateral_movement_px",
                "head_lateral_movement_px_w5_mean",
            ),
            axis=1,
        )

        out["torso_vertical_for_rules"] = out.apply(
            lambda r: self._prefer_window_mean(
                r,
                "torso_vertical_movement_px",
                "torso_vertical_movement_px_w5_mean",
            ),
            axis=1,
        )

        out["active_wrist_to_head_for_rules"] = out.apply(
            lambda r: self._prefer_window_mean(
                r,
                "active_wrist_to_opponent_head_px",
                "active_wrist_to_opponent_head_px_w5_mean",
            ),
            axis=1,
        )

        # Derivadas adicionais locais por lutador
        out["active_wrist_to_head_delta_px"] = out["active_wrist_to_opponent_head_px"].diff()
        out["distance_between_fighters_delta_px"] = out["distance_between_fighters_px"].diff()
        out["active_wrist_speed_delta_px"] = out["active_wrist_speed_px"].diff()

        out["plausible_elbow_active"] = out["active_elbow_angle_deg"].apply(
            lambda x: self._within_range(
                x,
                self.config.min_plausible_elbow_angle_deg,
                self.config.max_plausible_elbow_angle_deg,
            )
        )

        out["plausible_knee"] = out["min_knee_angle_deg"].apply(
            lambda x: self._within_range(
                x,
                self.config.min_plausible_knee_angle_deg,
                self.config.max_plausible_knee_angle_deg,
            )
        )

        out["plausible_head_vertical"] = (
            out["head_vertical_movement_px"] <= thresholds["max_plausible_head_vertical"]
        ).fillna(False)

        out["plausible_torso_vertical"] = (
            out["torso_vertical_movement_px"] <= thresholds["max_plausible_torso_vertical"]
        ).fillna(False)

        out["quality_multiplier"] = out["pose_quality_flag"].apply(self._confidence_bonus)

        # -------------------------
        # JAB
        # -------------------------
        jab_speed_ok = out["active_wrist_speed_for_rules"] >= thresholds["jab_speed"]
        jab_extension_ok = out["active_arm_extension_px"] >= thresholds["jab_extension"]

        # cotovelo agora é auxiliar, não dominante
        jab_elbow_ok = out["active_elbow_angle_deg"].between(
            self.config.min_jab_elbow_angle_deg,
            self.config.max_jab_elbow_angle_deg,
            inclusive="both",
        )

        jab_head_dist_ok = out["active_wrist_to_head_for_rules"] <= thresholds["jab_head_dist"]
        jab_fighter_dist_ok = out["distance_between_fighters_px"] <= thresholds["jab_fighter_distance"]

        # aproximação real à cabeça
        jab_approach_ok = out["active_wrist_to_head_delta_px"] <= (-0.5)

        jab_quality_ok = out["mean_visibility"] >= self.config.min_mean_visibility
        jab_plausibility_ok = out["plausible_elbow_active"].fillna(False)

        jab_support_count = (
            jab_extension_ok.fillna(False).astype(int)
            + jab_elbow_ok.fillna(False).astype(int)
            + jab_head_dist_ok.fillna(False).astype(int)
            + jab_fighter_dist_ok.fillna(False).astype(int)
            + jab_approach_ok.fillna(False).astype(int)
        )

        jab_speed_score = out["active_wrist_speed_for_rules"].apply(
            lambda x: self._bounded_linear(
                x,
                thresholds["jab_speed"] * 0.88,
                thresholds["jab_speed"] * 1.60,
            )
        )
        jab_extension_score = out["active_arm_extension_px"].apply(
            lambda x: self._bounded_linear(
                x,
                thresholds["jab_extension"] * 0.92,
                thresholds["jab_extension"] * 1.28,
            )
        )
        jab_head_dist_score = out["active_wrist_to_head_for_rules"].apply(
            lambda x: self._bounded_inverse(
                x,
                thresholds["jab_head_dist"] * 0.58,
                thresholds["jab_head_dist"] * 1.30,
            )
        )
        jab_fighter_dist_score = out["distance_between_fighters_px"].apply(
            lambda x: self._bounded_inverse(
                x,
                thresholds["jab_fighter_distance"] * 0.80,
                thresholds["jab_fighter_distance"] * 1.15,
            )
        )
        jab_approach_score = out["active_wrist_to_head_delta_px"].apply(
            lambda x: self._bounded_inverse(
                x,
                -thresholds["body_scale"] * 0.14,
                thresholds["body_scale"] * 0.06,
            )
        )
        jab_elbow_score = out["active_elbow_angle_deg"].apply(
            lambda x: self._bounded_linear(
                x,
                self.config.min_jab_elbow_angle_deg,
                min(self.config.max_jab_elbow_angle_deg, 165.0),
            )
        )

        out["jab_score"] = (
            (
                (0.33 * jab_speed_score)
                + (0.22 * jab_head_dist_score)
                + (0.18 * jab_extension_score)
                + (0.14 * jab_fighter_dist_score)
                + (0.09 * jab_approach_score)
                + (0.04 * jab_elbow_score)
            )
            * out["quality_multiplier"]
        ).clip(lower=0.0, upper=0.97)

        out["jab_candidate"] = (
            jab_speed_ok.fillna(False)
            & jab_quality_ok.fillna(False)
            & jab_plausibility_ok
            & jab_head_dist_ok.fillna(False)
            & jab_fighter_dist_ok.fillna(False)
            & (jab_support_count >= 3)
            & (out["jab_score"] >= self.config.min_jab_score_keep)
        )

        # rejeições duras
        out.loc[
            ~jab_plausibility_ok
            | (out["active_wrist_to_opponent_head_px"] > thresholds["jab_head_dist"] * 1.45)
            | (out["distance_between_fighters_px"] > thresholds["jab_fighter_distance"] * 1.18)
            | (
                (out["active_wrist_speed_for_rules"] >= thresholds["jab_speed"] * 0.95)
                & (out["active_wrist_to_head_delta_px"] > thresholds["body_scale"] * 0.03)
            ),
            ["jab_candidate", "jab_score"],
        ] = [False, 0.0]

        # -------------------------
        # SLIP
        # -------------------------
        slip_lateral_ok = out["head_lateral_for_rules"] >= thresholds["slip_lateral"]
        slip_vertical_ok = out["head_vertical_for_rules"] <= thresholds["slip_vertical_max"]
        slip_low_wrist_ok = out["max_wrist_speed_px"] <= thresholds["low_wrist_speed"]
        slip_head_offset_ok = out["abs_head_to_torso_dx"] >= thresholds["slip_head_offset"]
        slip_quality_ok = out["mean_visibility"] >= self.config.min_mean_visibility

        if "head_dy_px" in out.columns:
            slip_direction_ok = out["head_dy_px"].abs() <= max(3.5, thresholds["slip_vertical_max"] * 0.85)
        else:
            slip_direction_ok = pd.Series(True, index=out.index)

        slip_support_count = (
            slip_vertical_ok.fillna(False).astype(int)
            + slip_low_wrist_ok.fillna(False).astype(int)
            + slip_head_offset_ok.fillna(False).astype(int)
            + slip_direction_ok.fillna(False).astype(int)
        )

        slip_lateral_score = out["head_lateral_for_rules"].apply(
            lambda x: self._bounded_linear(
                x,
                thresholds["slip_lateral"] * 0.95,
                thresholds["slip_lateral"] * 1.95,
            )
        )
        slip_vertical_score = out["head_vertical_for_rules"].apply(
            lambda x: self._bounded_inverse(
                x,
                max(0.0, thresholds["slip_vertical_max"] * 0.35),
                thresholds["slip_vertical_max"] * 1.45,
            )
        )
        slip_wrist_score = out["max_wrist_speed_px"].apply(
            lambda x: self._bounded_inverse(
                x,
                thresholds["low_wrist_speed"] * 0.70,
                thresholds["low_wrist_speed"] * 1.45,
            )
        )
        slip_offset_score = out["abs_head_to_torso_dx"].apply(
            lambda x: self._bounded_linear(
                x,
                thresholds["slip_head_offset"] * 0.95,
                thresholds["slip_head_offset"] * 1.90,
            )
        )

        if "head_dy_px" in out.columns:
            slip_direction_score = out["head_dy_px"].abs().apply(
                lambda x: self._bounded_inverse(
                    x,
                    1.3,
                    max(3.8, thresholds["slip_vertical_max"] * 1.45),
                )
            )
        else:
            slip_direction_score = pd.Series(0.5, index=out.index)

        out["slip_score"] = (
            (
                (0.34 * slip_lateral_score)
                + (0.18 * slip_vertical_score)
                + (0.16 * slip_wrist_score)
                + (0.22 * slip_offset_score)
                + (0.10 * slip_direction_score)
            )
            * out["quality_multiplier"]
        ).clip(lower=0.0, upper=0.96)

        out["slip_candidate"] = (
            slip_lateral_ok.fillna(False)
            & slip_quality_ok.fillna(False)
            & (slip_support_count >= 3)
            & (out["slip_score"] >= self.config.min_slip_score_keep)
        )

        out.loc[out["jab_score"] >= self.config.jab_blocks_slip_score, "slip_candidate"] = False

        out.loc[
            (out["max_wrist_speed_px"] > thresholds["low_wrist_speed"] * 1.65)
            | (out["head_vertical_movement_px"] > thresholds["slip_vertical_max"] * 1.95),
            ["slip_candidate", "slip_score"],
        ] = [False, 0.0]

        # -------------------------
        # DUCK
        # -------------------------
        duck_vertical_ok = out["head_vertical_for_rules"] >= thresholds["duck_vertical"]
        duck_torso_vertical_ok = out["torso_vertical_for_rules"] >= thresholds["duck_torso_vertical"]
        duck_knee_ok = out["min_knee_angle_deg"] <= thresholds["duck_knee_angle"]
        duck_low_wrist_ok = out["max_wrist_speed_px"] <= max(
            thresholds["low_wrist_speed"] * 1.25,
            thresholds["jab_speed"] * 0.72,
        )
        duck_quality_ok = out["mean_visibility"] >= self.config.min_mean_visibility

        if "head_dy_px" in out.columns and "torso_dy_px" in out.columns:
            duck_direction_ok = (
                out["head_dy_px"].abs() >= max(4.0, thresholds["duck_vertical"] * 0.45)
            ) & (
                out["torso_dy_px"].abs() >= max(3.0, thresholds["duck_torso_vertical"] * 0.35)
            )
        else:
            duck_direction_ok = pd.Series(True, index=out.index)

        duck_support_count = (
            duck_torso_vertical_ok.fillna(False).astype(int)
            + duck_knee_ok.fillna(False).astype(int)
            + duck_low_wrist_ok.fillna(False).astype(int)
            + duck_direction_ok.fillna(False).astype(int)
        )

        duck_vertical_score = out["head_vertical_for_rules"].apply(
            lambda x: self._bounded_linear(
                x,
                thresholds["duck_vertical"] * 0.82,
                thresholds["duck_vertical"] * 2.15,
            )
        )
        duck_torso_score = out["torso_vertical_for_rules"].apply(
            lambda x: self._bounded_linear(
                x,
                thresholds["duck_torso_vertical"] * 0.82,
                thresholds["duck_torso_vertical"] * 2.35,
            )
        )
        duck_knee_score = out["min_knee_angle_deg"].apply(
            lambda x: self._bounded_inverse(
                x,
                max(55.0, thresholds["duck_knee_angle"] * 0.48),
                thresholds["duck_knee_angle"] * 1.10,
            )
        )
        duck_wrist_score = out["max_wrist_speed_px"].apply(
            lambda x: self._bounded_inverse(
                x,
                thresholds["low_wrist_speed"] * 0.70,
                thresholds["jab_speed"] * 0.95,
            )
        )

        if "head_dy_px" in out.columns and "torso_dy_px" in out.columns:
            duck_direction_score = (
                out["head_dy_px"].abs().apply(
                    lambda x: self._bounded_linear(
                        x,
                        thresholds["duck_vertical"] * 0.35,
                        thresholds["duck_vertical"] * 1.60,
                    )
                )
                + out["torso_dy_px"].abs().apply(
                    lambda x: self._bounded_linear(
                        x,
                        thresholds["duck_torso_vertical"] * 0.30,
                        thresholds["duck_torso_vertical"] * 1.80,
                    )
                )
            ) / 2.0
        else:
            duck_direction_score = pd.Series(0.5, index=out.index)

        # menor dependência de joelho
        out["duck_score"] = (
            (
                (0.31 * duck_vertical_score)
                + (0.29 * duck_torso_score)
                + (0.12 * duck_knee_score)
                + (0.12 * duck_wrist_score)
                + (0.16 * duck_direction_score)
            )
            * out["quality_multiplier"]
        ).clip(lower=0.0, upper=0.96)

        out["duck_candidate"] = (
            duck_vertical_ok.fillna(False)
            & duck_quality_ok.fillna(False)
            & out["plausible_head_vertical"].fillna(False)
            & out["plausible_torso_vertical"].fillna(False)
            & (duck_support_count >= 3)
            & (out["duck_score"] >= self.config.min_duck_score_keep)
        )

        out.loc[
            (~out["plausible_head_vertical"])
            | (~out["plausible_torso_vertical"]),
            ["duck_candidate", "duck_score"],
        ] = [False, 0.0]

        out.loc[
            (out["head_vertical_movement_px"] > thresholds["max_plausible_head_vertical"])
            | (out["torso_vertical_movement_px"] > thresholds["max_plausible_torso_vertical"]),
            ["duck_candidate", "duck_score"],
        ] = [False, 0.0]

        out.loc[out["jab_score"] >= self.config.jab_blocks_duck_score, "duck_candidate"] = False

        # conflitos
        conflict_slip_duck = (out["slip_candidate"] == True) & (out["duck_candidate"] == True)
        out.loc[
            conflict_slip_duck & (out["duck_score"] > out["slip_score"]),
            "slip_candidate"
        ] = False
        out.loc[
            conflict_slip_duck & (out["slip_score"] >= out["duck_score"]),
            "duck_candidate"
        ] = False

        conflict_jab_slip = (out["jab_candidate"] == True) & (out["slip_candidate"] == True)
        out.loc[
            conflict_jab_slip & (out["jab_score"] >= out["slip_score"]),
            "slip_candidate"
        ] = False
        out.loc[
            conflict_jab_slip & (out["slip_score"] > out["jab_score"]),
            "jab_candidate"
        ] = False

        conflict_jab_duck = (out["jab_candidate"] == True) & (out["duck_candidate"] == True)
        out.loc[
            conflict_jab_duck & (out["jab_score"] >= out["duck_score"]),
            "duck_candidate"
        ] = False
        out.loc[
            conflict_jab_duck & (out["duck_score"] > out["jab_score"]),
            "jab_candidate"
        ] = False

        return out

    # ============================================================
    # Agrupamento de frames
    # ============================================================

    def _group_candidate_rows(
        self,
        candidate_rows: pd.DataFrame,
        fighter_id: int,
        event_type: str,
        score_col: str,
    ) -> list[dict[str, Any]]:
        if candidate_rows.empty:
            return []

        events: list[dict[str, Any]] = []
        current_group: list[dict[str, Any]] = []

        rows = candidate_rows.sort_values("frame").to_dict("records")

        for row in rows:
            if not current_group:
                current_group = [row]
                continue

            prev_frame = int(current_group[-1]["frame"])
            current_frame = int(row["frame"])

            if current_frame - prev_frame <= self.config.max_frame_gap:
                current_group.append(row)
            else:
                event = self._finalize_event_group(
                    group=current_group,
                    fighter_id=fighter_id,
                    event_type=event_type,
                    score_col=score_col,
                )
                if event is not None:
                    events.append(event)
                current_group = [row]

        if current_group:
            event = self._finalize_event_group(
                group=current_group,
                fighter_id=fighter_id,
                event_type=event_type,
                score_col=score_col,
            )
            if event is not None:
                events.append(event)

        return events

    def _minimum_frames_for_event(self, event_type: str) -> int:
        if event_type == "jab":
            return self.config.min_frames_jab
        if event_type == "slip":
            return self.config.min_frames_slip
        if event_type == "duck":
            return self.config.min_frames_duck
        return 1

    def _finalize_event_group(
        self,
        group: list[dict[str, Any]],
        fighter_id: int,
        event_type: str,
        score_col: str,
    ) -> dict[str, Any] | None:
        if not group:
            return None

        group_df = pd.DataFrame(group).sort_values("frame").reset_index(drop=True)

        start_frame = int(group_df["frame"].min())
        end_frame = int(group_df["frame"].max())
        duration_frames = int(end_frame - start_frame + 1)
        duration_s = duration_frames / self.config.fps

        peak_idx = group_df[score_col].astype(float).idxmax()
        peak_row = group_df.loc[peak_idx]

        peak_frame = int(peak_row["frame"])
        score_max = float(group_df[score_col].max())
        score_mean = float(group_df[score_col].mean())

        min_frames_required = self._minimum_frames_for_event(event_type)

        if duration_frames < min_frames_required:
            if score_max < 0.80:
                return None

        if score_mean < 0.40:
            return None

        confidence = self._score_to_confidence(score_max)
        notes = self._build_event_note(event_type=event_type, peak_row=peak_row)

        return {
            "fighter_id": int(fighter_id),
            "event_type": str(event_type),
            "start_frame": start_frame,
            "end_frame": end_frame,
            "peak_frame": peak_frame,
            "start_time_s": round(start_frame / self.config.fps, 3),
            "end_time_s": round(end_frame / self.config.fps, 3),
            "duration_frames": duration_frames,
            "duration_s": round(duration_s, 3),
            "score_max": round(score_max, 4),
            "score_mean": round(score_mean, 4),
            "confidence": confidence,
            "notes": notes,
        }

    # ============================================================
    # Notes
    # ============================================================

    def _build_event_note(self, event_type: str, peak_row: pd.Series) -> str:
        if event_type == "jab":
            side = peak_row.get("active_side", "desconhecido")
            speed = peak_row.get("active_wrist_speed_px", np.nan)
            elbow = peak_row.get("active_elbow_angle_deg", np.nan)
            dist = peak_row.get("active_wrist_to_opponent_head_px", np.nan)
            extension = peak_row.get("active_arm_extension_px", np.nan)
            return (
                f"pico de punho {side} | wrist_speed={self._fmt(speed)} px | "
                f"elbow={self._fmt(elbow)}° | arm_ext={self._fmt(extension)} px | "
                f"wrist_to_head={self._fmt(dist)} px"
            )

        if event_type == "slip":
            lat = peak_row.get("head_lateral_movement_px", np.nan)
            vert = peak_row.get("head_vertical_movement_px", np.nan)
            wrist = peak_row.get("max_wrist_speed_px", np.nan)
            head_offset = peak_row.get("abs_head_to_torso_dx", np.nan)
            return (
                f"deslocamento lateral de cabeça | head_lat={self._fmt(lat)} px | "
                f"head_vert={self._fmt(vert)} px | head_offset={self._fmt(head_offset)} px | "
                f"wrist_speed={self._fmt(wrist)} px"
            )

        if event_type == "duck":
            vert = peak_row.get("head_vertical_movement_px", np.nan)
            knee = peak_row.get("min_knee_angle_deg", np.nan)
            torso = peak_row.get("torso_vertical_movement_px", np.nan)
            return (
                f"queda vertical de cabeça/corpo | head_vert={self._fmt(vert)} px | "
                f"knee={self._fmt(knee)}° | torso_vert={self._fmt(torso)} px"
            )

        return "evento heurístico"

    @staticmethod
    def _fmt(value: Any) -> str:
        if pd.isna(value):
            return "nan"
        return f"{float(value):.2f}"