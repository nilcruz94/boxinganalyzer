from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class PosePostprocessConfig:
    min_visibility: float = 0.20
    strong_visibility: float = 0.55
    max_interp_gap_frames: int = 2
    max_jump_px: float = 180.0
    min_landmarks_for_medium_quality: int = 18
    min_landmarks_for_high_quality: int = 24
    min_mean_visibility_for_medium: float = 0.35
    min_mean_visibility_for_high: float = 0.58


class PosePostprocessor:
    """
    Pós-processamento de landmarks de pose.

    Objetivos:
    - limpar pontos muito ruins;
    - remover outliers de posição;
    - interpolar pequenas falhas curtas por lutador/landmark;
    - calcular métricas de qualidade da pose por frame;
    - devolver um DataFrame consistente para a etapa de features.
    """

    def __init__(self, config: PosePostprocessConfig | None = None) -> None:
        self.config = config or PosePostprocessConfig()

    @staticmethod
    def _required_columns() -> list[str]:
        return [
            "frame",
            "fighter_id",
            "track_id",
            "landmark_id",
            "landmark_name",
            "x",
            "y",
            "z",
            "visibility",
        ]

    def _validate(self, pose_df: pd.DataFrame) -> pd.DataFrame:
        required = set(self._required_columns())
        missing = required - set(pose_df.columns)
        if missing:
            raise ValueError(f"Pose DataFrame sem colunas obrigatórias: {sorted(missing)}")

        df = pose_df.copy()
        df["frame"] = pd.to_numeric(df["frame"], errors="coerce").astype("Int64")
        df["fighter_id"] = pd.to_numeric(df["fighter_id"], errors="coerce").astype("Int64")
        df["landmark_id"] = pd.to_numeric(df["landmark_id"], errors="coerce").astype("Int64")
        df["x"] = pd.to_numeric(df["x"], errors="coerce")
        df["y"] = pd.to_numeric(df["y"], errors="coerce")
        df["z"] = pd.to_numeric(df["z"], errors="coerce")
        df["visibility"] = pd.to_numeric(df["visibility"], errors="coerce")

        df = df.dropna(subset=["frame", "fighter_id", "landmark_id", "x", "y", "z", "visibility"])
        df["frame"] = df["frame"].astype(int)
        df["fighter_id"] = df["fighter_id"].astype(int)
        df["landmark_id"] = df["landmark_id"].astype(int)

        df = df.sort_values(
            by=["fighter_id", "landmark_id", "frame"],
            ascending=[True, True, True],
        ).reset_index(drop=True)

        return df

    @staticmethod
    def _euclidean(x1: float, y1: float, x2: float, y2: float) -> float:
        return float(math.hypot(x2 - x1, y2 - y1))

    def _drop_very_low_visibility(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.loc[df["visibility"] >= self.config.min_visibility].copy()

    def _remove_position_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove saltos absurdos dentro de cada sequência fighter_id + landmark_id.
        Não é para suavizar tudo, apenas eliminar pontos evidentemente errados.
        """
        kept_groups: list[pd.DataFrame] = []

        for (_, _,), group in df.groupby(["fighter_id", "landmark_id"]):
            group = group.sort_values("frame").copy()

            keep_mask = np.ones(len(group), dtype=bool)

            prev_x = None
            prev_y = None
            prev_frame = None

            for i, row in enumerate(group.itertuples(index=False)):
                x = float(row.x)
                y = float(row.y)
                frame = int(row.frame)

                if prev_x is None:
                    prev_x = x
                    prev_y = y
                    prev_frame = frame
                    continue

                frame_gap = max(1, frame - prev_frame)
                adaptive_jump = self.config.max_jump_px + (frame_gap * 12.0)

                dist = self._euclidean(prev_x, prev_y, x, y)
                if dist > adaptive_jump and float(row.visibility) < self.config.strong_visibility:
                    keep_mask[i] = False
                    continue

                prev_x = x
                prev_y = y
                prev_frame = frame

            kept_groups.append(group.loc[keep_mask])

        if not kept_groups:
            return df.iloc[0:0].copy()

        return pd.concat(kept_groups, ignore_index=True)

    def _interpolate_short_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Interpola pequenas lacunas dentro de cada fighter_id + landmark_id.
        """
        filled_groups: list[pd.DataFrame] = []

        for (fighter_id, landmark_id), group in df.groupby(["fighter_id", "landmark_id"]):
            group = group.sort_values("frame").copy()

            if len(group) <= 1:
                filled_groups.append(group)
                continue

            rows: list[dict] = []
            records = group.to_dict("records")

            for idx, current in enumerate(records[:-1]):
                rows.append(current)

                nxt = records[idx + 1]
                current_frame = int(current["frame"])
                next_frame = int(nxt["frame"])
                gap = next_frame - current_frame - 1

                if gap <= 0:
                    continue

                if gap > self.config.max_interp_gap_frames:
                    continue

                x1, y1, z1, v1 = (
                    float(current["x"]),
                    float(current["y"]),
                    float(current["z"]),
                    float(current["visibility"]),
                )
                x2, y2, z2, v2 = (
                    float(nxt["x"]),
                    float(nxt["y"]),
                    float(nxt["z"]),
                    float(nxt["visibility"]),
                )

                for missing_offset in range(1, gap + 1):
                    t = missing_offset / (gap + 1)

                    rows.append(
                        {
                            "frame": current_frame + missing_offset,
                            "fighter_id": int(fighter_id),
                            "track_id": current.get("track_id"),
                            "landmark_id": int(landmark_id),
                            "landmark_name": current.get("landmark_name"),
                            "x": (1.0 - t) * x1 + t * x2,
                            "y": (1.0 - t) * y1 + t * y2,
                            "z": (1.0 - t) * z1 + t * z2,
                            "visibility": min(v1, v2) * 0.85,
                        }
                    )

            rows.append(records[-1])
            filled_groups.append(pd.DataFrame(rows))

        if not filled_groups:
            return df.iloc[0:0].copy()

        out = pd.concat(filled_groups, ignore_index=True)
        out = out.sort_values(
            by=["fighter_id", "landmark_id", "frame"],
            ascending=[True, True, True],
        ).reset_index(drop=True)
        return out

    def _compute_pose_quality_by_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Gera métricas de qualidade por frame e por lutador.
        """
        grouped = (
            df.groupby(["frame", "fighter_id"], as_index=False)
            .agg(
                mean_visibility=("visibility", "mean"),
                visible_landmark_count=("landmark_id", "count"),
            )
            .copy()
        )

        qualities: list[str] = []

        for row in grouped.itertuples(index=False):
            mean_visibility = float(row.mean_visibility)
            visible_landmark_count = int(row.visible_landmark_count)

            if (
                visible_landmark_count >= self.config.min_landmarks_for_high_quality
                and mean_visibility >= self.config.min_mean_visibility_for_high
            ):
                qualities.append("alta")
            elif (
                visible_landmark_count >= self.config.min_landmarks_for_medium_quality
                and mean_visibility >= self.config.min_mean_visibility_for_medium
            ):
                qualities.append("media")
            else:
                qualities.append("baixa")

        grouped["pose_quality_flag"] = qualities
        return grouped

    def _merge_quality_back(self, df: pd.DataFrame, quality_df: pd.DataFrame) -> pd.DataFrame:
        out = df.merge(
            quality_df,
            on=["frame", "fighter_id"],
            how="left",
        )
        return out

    def process(self, pose_df: pd.DataFrame) -> pd.DataFrame:
        """
        Fluxo principal de pós-processamento.
        """
        df = self._validate(pose_df)

        if df.empty:
            out = df.copy()
            out["mean_visibility"] = pd.Series(dtype=float)
            out["visible_landmark_count"] = pd.Series(dtype=int)
            out["pose_quality_flag"] = pd.Series(dtype=object)
            return out

        df = self._drop_very_low_visibility(df)
        df = self._remove_position_outliers(df)
        df = self._interpolate_short_gaps(df)

        quality_df = self._compute_pose_quality_by_frame(df)
        df = self._merge_quality_back(df, quality_df)

        df = df.sort_values(
            by=["frame", "fighter_id", "landmark_id"],
            ascending=[True, True, True],
        ).reset_index(drop=True)

        return df


def postprocess_pose_dataframe(
    pose_df: pd.DataFrame,
    config: PosePostprocessConfig | None = None,
) -> pd.DataFrame:
    processor = PosePostprocessor(config=config)
    return processor.process(pose_df)