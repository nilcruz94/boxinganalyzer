from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.features.angles import AngleBuilder
from src.features.distances import DistanceBuilder, DistanceConfig
from src.features.kinematics import KinematicsBuilder, KinematicsConfig
from src.features.temporal_windows import TemporalWindowBuilder, TemporalWindowConfig


@dataclass
class FeatureBuilderConfig:
    """
    Configurações principais para extração de features.

    visibility_threshold:
        landmarks abaixo desse valor continuam no DataFrame,
        mas não entram em certos cálculos mais sensíveis quando houver alternativa.

    smoothing_window:
        janela de suavização simples usada em séries temporais.

    min_track_rows:
        mínimo de frames por lutador para certas derivadas temporais fazerem sentido.

    temporal_window:
        janela usada para rolling stats adicionais.
    """

    visibility_threshold: float = 0.35
    smoothing_window: int = 3
    min_track_rows: int = 3
    temporal_window: int = 5


class FeatureBuilder:
    """
    Constrói features por frame e por lutador a partir do CSV de pose.

    Entrada esperada:
    - DataFrame em formato longo com colunas:
      frame, fighter_id, track_id, landmark_id, landmark_name, x, y, z, visibility

    Também aceita, opcionalmente, colunas já vindas do pose_postprocess:
    - mean_visibility
    - visible_landmark_count
    - pose_quality_flag

    Saída:
    - DataFrame em formato tabular por frame/lutador, com features como:
      * torso_center_x / torso_center_y
      * head_x / head_y
      * left_wrist_speed_px, right_wrist_speed_px
      * head_lateral_movement_px, head_vertical_movement_px
      * torso_speed_px
      * left_elbow_angle_deg, right_elbow_angle_deg
      * shoulder_width_px, hip_width_px
      * left_arm_extension_px, right_arm_extension_px
      * distance_between_fighters_px
      * torso_dx_to_opponent_px / torso_dy_to_opponent_px
      * body_scale_px
      * active_side / active_wrist_speed_px / active_arm_extension_px
      * rolling stats úteis para heurísticas
    """

    REQUIRED_COLUMNS = {
        "frame",
        "fighter_id",
        "track_id",
        "landmark_id",
        "landmark_name",
        "x",
        "y",
        "z",
        "visibility",
    }

    IMPORTANT_LANDMARKS = [
        "nose",
        "left_eye",
        "right_eye",
        "left_ear",
        "right_ear",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    ]

    OPTIONAL_POSE_QUALITY_COLUMNS = [
        "mean_visibility",
        "visible_landmark_count",
        "pose_quality_flag",
    ]

    def __init__(
        self,
        fps: float = 30.0,
        config: FeatureBuilderConfig | None = None,
    ) -> None:
        self.fps = float(fps) if fps > 0 else 30.0
        self.config = config or FeatureBuilderConfig()

        self.angle_builder = AngleBuilder()
        self.distance_builder = DistanceBuilder(
            DistanceConfig(normalize_by_body_scale=False)
        )
        self.kinematics_builder = KinematicsBuilder(
            KinematicsConfig(
                smoothing_window=self.config.smoothing_window,
                fps=self.fps,
            )
        )
        self.temporal_builder = TemporalWindowBuilder(
            TemporalWindowConfig(
                group_col="fighter_id",
                frame_col="frame",
                center=True,
                min_periods=1,
            )
        )

    # ============================================================
    # API pública
    # ============================================================

    def build_from_pose_csv(self, pose_csv_path: str | Path) -> pd.DataFrame:
        pose_csv_path = Path(pose_csv_path)
        if not pose_csv_path.exists():
            raise FileNotFoundError(f"CSV de pose não encontrado: {pose_csv_path}")

        pose_df = pd.read_csv(pose_csv_path)
        return self.build_from_pose_df(pose_df)

    def build_from_pose_df(self, pose_df: pd.DataFrame) -> pd.DataFrame:
        self._validate_pose_df(pose_df)

        if pose_df.empty:
            return pd.DataFrame()

        cleaned = self._prepare_pose_rows(pose_df)
        wide = self._pivot_pose_to_wide(cleaned)
        wide = self._ensure_expected_columns(wide)

        wide = self._add_core_points(wide)
        wide = self._add_distance_features(wide)
        wide = self._add_angle_features(wide)
        wide = self._add_temporal_features(wide)
        wide = self._add_opponent_features(wide)
        wide = self._add_quality_flags(wide)
        wide = self._add_active_side_features(wide)
        wide = self._add_temporal_window_features(wide)
        wide = self._final_cleanup(wide)

        wide = wide.sort_values(["frame", "fighter_id"]).reset_index(drop=True)
        return wide

    def save_features_csv(
        self,
        features_df: pd.DataFrame,
        output_csv_path: str | Path,
    ) -> Path:
        output_csv_path = Path(output_csv_path)
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        features_df.to_csv(output_csv_path, index=False)
        return output_csv_path

    # ============================================================
    # Validação / preparação
    # ============================================================

    def _validate_pose_df(self, pose_df: pd.DataFrame) -> None:
        missing = self.REQUIRED_COLUMNS - set(pose_df.columns)
        if missing:
            raise ValueError(f"Pose DataFrame sem colunas obrigatórias: {sorted(missing)}")

    def _prepare_pose_rows(self, pose_df: pd.DataFrame) -> pd.DataFrame:
        df = pose_df.copy()

        df["frame"] = df["frame"].astype(int)
        df["fighter_id"] = df["fighter_id"].astype(int)
        df["landmark_name"] = df["landmark_name"].astype(str)
        df["x"] = pd.to_numeric(df["x"], errors="coerce")
        df["y"] = pd.to_numeric(df["y"], errors="coerce")
        df["z"] = pd.to_numeric(df["z"], errors="coerce")
        df["visibility"] = pd.to_numeric(df["visibility"], errors="coerce")

        if "track_id" not in df.columns:
            df["track_id"] = np.nan

        for optional_col in self.OPTIONAL_POSE_QUALITY_COLUMNS:
            if optional_col in df.columns:
                if optional_col == "pose_quality_flag":
                    df[optional_col] = df[optional_col].astype(str)
                else:
                    df[optional_col] = pd.to_numeric(df[optional_col], errors="coerce")

        df = (
            df.sort_values(
                by=["frame", "fighter_id", "landmark_name", "visibility"],
                ascending=[True, True, True, False],
            )
            .drop_duplicates(subset=["frame", "fighter_id", "landmark_name"], keep="first")
            .reset_index(drop=True)
        )

        return df

    def _pivot_pose_to_wide(self, pose_df: pd.DataFrame) -> pd.DataFrame:
        pivot = pose_df.pivot_table(
            index=["frame", "fighter_id", "track_id"],
            columns="landmark_name",
            values=["x", "y", "z", "visibility"],
            aggfunc="first",
        )

        pivot.columns = [f"{landmark}_{coord}" for coord, landmark in pivot.columns]
        wide = pivot.reset_index()

        extra_cols = [c for c in self.OPTIONAL_POSE_QUALITY_COLUMNS if c in pose_df.columns]
        if extra_cols:
            quality_df = (
                pose_df[["frame", "fighter_id", *extra_cols]]
                .drop_duplicates(subset=["frame", "fighter_id"], keep="first")
                .reset_index(drop=True)
            )
            wide = wide.merge(quality_df, on=["frame", "fighter_id"], how="left")

        wide = wide.sort_values(["fighter_id", "frame"]).reset_index(drop=True)
        return wide

    def _ensure_expected_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for landmark in self.IMPORTANT_LANDMARKS:
            for suffix in ("x", "y", "z", "visibility"):
                col = f"{landmark}_{suffix}"
                if col not in out.columns:
                    out[col] = np.nan
        return out

    # ============================================================
    # Pontos-base (cabeça, tronco, etc.)
    # ============================================================

    def _safe_mean(self, values: Iterable[float]) -> float:
        vals = [v for v in values if pd.notna(v)]
        if not vals:
            return np.nan
        return float(np.mean(vals))

    def _visibility_ok(self, value: float | int | None) -> bool:
        if pd.isna(value):
            return False
        return float(value) >= self.config.visibility_threshold

    def _pick_best_head_point_x(self, row: pd.Series) -> float:
        candidates = []

        for landmark in ("nose", "left_eye", "right_eye", "left_ear", "right_ear"):
            x = row.get(f"{landmark}_x", np.nan)
            v = row.get(f"{landmark}_visibility", np.nan)
            if self._visibility_ok(v) and pd.notna(x):
                candidates.append(float(x))

        if candidates:
            return float(np.mean(candidates))

        return self._safe_mean(
            [
                row.get("nose_x", np.nan),
                row.get("left_eye_x", np.nan),
                row.get("right_eye_x", np.nan),
                row.get("left_ear_x", np.nan),
                row.get("right_ear_x", np.nan),
            ]
        )

    def _pick_best_head_point_y(self, row: pd.Series) -> float:
        candidates = []

        for landmark in ("nose", "left_eye", "right_eye", "left_ear", "right_ear"):
            y = row.get(f"{landmark}_y", np.nan)
            v = row.get(f"{landmark}_visibility", np.nan)
            if self._visibility_ok(v) and pd.notna(y):
                candidates.append(float(y))

        if candidates:
            return float(np.mean(candidates))

        return self._safe_mean(
            [
                row.get("nose_y", np.nan),
                row.get("left_eye_y", np.nan),
                row.get("right_eye_y", np.nan),
                row.get("left_ear_y", np.nan),
                row.get("right_ear_y", np.nan),
            ]
        )

    def _add_core_points(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        out["head_x"] = out.apply(self._pick_best_head_point_x, axis=1)
        out["head_y"] = out.apply(self._pick_best_head_point_y, axis=1)

        out["shoulder_center_x"] = out[
            ["left_shoulder_x", "right_shoulder_x"]
        ].mean(axis=1, skipna=True)
        out["shoulder_center_y"] = out[
            ["left_shoulder_y", "right_shoulder_y"]
        ].mean(axis=1, skipna=True)

        out["hip_center_x"] = out[
            ["left_hip_x", "right_hip_x"]
        ].mean(axis=1, skipna=True)
        out["hip_center_y"] = out[
            ["left_hip_y", "right_hip_y"]
        ].mean(axis=1, skipna=True)

        out["torso_center_x"] = out[
            ["shoulder_center_x", "hip_center_x"]
        ].mean(axis=1, skipna=True)
        out["torso_center_y"] = out[
            ["shoulder_center_y", "hip_center_y"]
        ].mean(axis=1, skipna=True)

        out["head_to_torso_dx"] = out["head_x"] - out["torso_center_x"]
        out["head_to_torso_dy"] = out["head_y"] - out["torso_center_y"]
        out["abs_head_to_torso_dx"] = out["head_to_torso_dx"].abs()
        out["abs_head_to_torso_dy"] = out["head_to_torso_dy"].abs()

        out["body_scale_px"] = out[
            ["left_shoulder_visibility", "right_shoulder_visibility",
             "left_hip_visibility", "right_hip_visibility"]
        ].notna().sum(axis=1)

        return out

    # ============================================================
    # Distâncias / extensões
    # ============================================================

    def _add_distance_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        out = self.distance_builder.add_body_width_distances(out)
        out = self.distance_builder.add_head_torso_distances(out)
        out = self.distance_builder.add_arm_distances(out)
        out = self.distance_builder.add_wrist_to_head_distances(out)

        # body_scale real: média de larguras corporais
        out["body_scale_px"] = out[
            ["shoulder_width_px", "hip_width_px", "stance_width_px"]
        ].mean(axis=1, skipna=True)

        return out

    # ============================================================
    # Ângulos
    # ============================================================

    def _add_angle_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        out = self.angle_builder.add_all_basic_angles(out)

        # compatibilidade com heuristics.py
        out["min_knee_angle_deg"] = out[
            ["left_knee_angle_deg", "right_knee_angle_deg"]
        ].min(axis=1, skipna=True)

        out["max_elbow_angle_deg"] = out[
            ["left_elbow_angle_deg", "right_elbow_angle_deg"]
        ].max(axis=1, skipna=True)

        return out

    # ============================================================
    # Features temporais
    # ============================================================

    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        out = self.kinematics_builder.add_xy_kinematics(
            out, "torso_center_x", "torso_center_y", "torso"
        )
        out = self.kinematics_builder.add_xy_kinematics(
            out, "head_x", "head_y", "head"
        )
        out = self.kinematics_builder.add_xy_kinematics(
            out, "left_wrist_x", "left_wrist_y", "left_wrist"
        )
        out = self.kinematics_builder.add_xy_kinematics(
            out, "right_wrist_x", "right_wrist_y", "right_wrist"
        )

        # compatibilidade explícita com seu pipeline
        out["head_lateral_movement_px"] = out["head_dx_px"].abs()
        out["head_vertical_movement_px"] = out["head_dy_px"].abs()

        out["torso_lateral_movement_px"] = out["torso_dx_px"].abs()
        out["torso_vertical_movement_px"] = out["torso_dy_px"].abs()

        return out

    # ============================================================
    # Features entre lutadores
    # ============================================================

    def _add_opponent_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        opponent = out[
            [
                "frame",
                "fighter_id",
                "torso_center_x",
                "torso_center_y",
                "head_x",
                "head_y",
                "left_wrist_x",
                "left_wrist_y",
                "right_wrist_x",
                "right_wrist_y",
            ]
        ].copy()

        opponent = opponent.rename(
            columns={
                "fighter_id": "opponent_fighter_id",
                "torso_center_x": "opponent_torso_center_x",
                "torso_center_y": "opponent_torso_center_y",
                "head_x": "opponent_head_x",
                "head_y": "opponent_head_y",
                "left_wrist_x": "opponent_left_wrist_x",
                "left_wrist_y": "opponent_left_wrist_y",
                "right_wrist_x": "opponent_right_wrist_x",
                "right_wrist_y": "opponent_right_wrist_y",
            }
        )

        merged = out.merge(opponent, on="frame", how="left")
        merged = merged[merged["fighter_id"] != merged["opponent_fighter_id"]].copy()

        merged = (
            merged.sort_values(["frame", "fighter_id", "opponent_fighter_id"])
            .drop_duplicates(subset=["frame", "fighter_id"], keep="first")
            .reset_index(drop=True)
        )

        merged = self.distance_builder.add_opponent_distances(merged)

        return merged

    # ============================================================
    # Qualidade / flags
    # ============================================================

    def _add_quality_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        visibility_cols = [col for col in out.columns if col.endswith("_visibility")]

        if "mean_visibility" not in out.columns:
            if visibility_cols:
                out["mean_visibility"] = out[visibility_cols].mean(axis=1, skipna=True)
            else:
                out["mean_visibility"] = np.nan

        if "visible_landmark_count" not in out.columns:
            if visibility_cols:
                out["visible_landmark_count"] = out[visibility_cols].ge(
                    self.config.visibility_threshold
                ).sum(axis=1)
            else:
                out["visible_landmark_count"] = 0

        if "pose_quality_flag" not in out.columns:
            out["pose_quality_flag"] = np.select(
                [
                    out["mean_visibility"] >= 0.75,
                    out["mean_visibility"] >= 0.50,
                    out["mean_visibility"] >= 0.30,
                ],
                [
                    "alta",
                    "media",
                    "baixa",
                ],
                default="muito_baixa",
            )

        return out

    # ============================================================
    # Lado ativo / features auxiliares
    # ============================================================

    def _add_active_side_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        left_metric = out["left_wrist_speed_px"].fillna(-np.inf)
        right_metric = out["right_wrist_speed_px"].fillna(-np.inf)

        out["active_side"] = np.select(
            [
                left_metric > right_metric,
                right_metric > left_metric,
            ],
            [
                "left",
                "right",
            ],
            default="none",
        )

        out["active_wrist_speed_px"] = np.where(
            out["active_side"] == "left",
            out["left_wrist_speed_px"],
            np.where(
                out["active_side"] == "right",
                out["right_wrist_speed_px"],
                np.nan,
            ),
        )

        out["active_elbow_angle_deg"] = np.where(
            out["active_side"] == "left",
            out["left_elbow_angle_deg"],
            np.where(
                out["active_side"] == "right",
                out["right_elbow_angle_deg"],
                np.nan,
            ),
        )

        out["active_arm_extension_px"] = np.where(
            out["active_side"] == "left",
            out["left_arm_extension_px"],
            np.where(
                out["active_side"] == "right",
                out["right_arm_extension_px"],
                np.nan,
            ),
        )

        out["active_wrist_to_opponent_head_px"] = np.where(
            out["active_side"] == "left",
            out["left_wrist_to_opponent_head_px"],
            np.where(
                out["active_side"] == "right",
                out["right_wrist_to_opponent_head_px"],
                np.nan,
            ),
        )

        out["max_wrist_speed_px"] = out[
            ["left_wrist_speed_px", "right_wrist_speed_px"]
        ].max(axis=1, skipna=True)

        out["max_arm_extension_px"] = out[
            ["left_arm_extension_px", "right_arm_extension_px"]
        ].max(axis=1, skipna=True)

        out["min_wrist_to_opponent_head_px"] = out[
            ["left_wrist_to_opponent_head_px", "right_wrist_to_opponent_head_px"]
        ].min(axis=1, skipna=True)

        return out

    # ============================================================
    # Temporal window features
    # ============================================================

    def _add_temporal_window_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        w = max(3, int(self.config.temporal_window))

        temporal_cols = [
            "active_wrist_speed_px",
            "head_vertical_movement_px",
            "head_lateral_movement_px",
            "torso_vertical_movement_px",
            "min_wrist_to_opponent_head_px",
            "active_wrist_to_opponent_head_px",
        ]

        for col in temporal_cols:
            if col not in out.columns:
                continue

            out = self.temporal_builder.add_rolling_stat(out, col, w, agg="mean")
            out = self.temporal_builder.add_rolling_stat(out, col, w, agg="max")
            out = self.temporal_builder.add_rolling_stat(out, col, w, agg="min")

            out = self.temporal_builder.add_delta_from_lag(out, col, lag=1)
            out = self.temporal_builder.add_local_peak_flag(out, col, window=w)
            out = self.temporal_builder.add_local_valley_flag(out, col, window=w)

        return out

    # ============================================================
    # Limpeza final
    # ============================================================

    def _final_cleanup(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        # evita inf gerado em comparações/divisões futuras
        numeric_cols = out.select_dtypes(include=[np.number]).columns
        out[numeric_cols] = out[numeric_cols].replace([np.inf, -np.inf], np.nan)

        # ordenação final
        out = out.sort_values(["fighter_id", "frame"]).reset_index(drop=True)
        return out