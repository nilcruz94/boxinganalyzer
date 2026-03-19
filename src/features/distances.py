from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DistanceConfig:
    """
    Configurações para cálculos de distância.

    normalize_by_body_scale:
        quando True, cria também colunas normalizadas por body_scale_px
        quando essa coluna existir no DataFrame.
    """
    normalize_by_body_scale: bool = False


class DistanceBuilder:
    """
    Utilitário para cálculo de distâncias geométricas em features de pose.

    Pensado para boxe:
    - largura de ombros e quadris;
    - extensão de braço;
    - punho até cabeça do oponente;
    - cabeça até tronco;
    - distância entre lutadores;
    - distâncias auxiliares para heurísticas e treino.
    """

    def __init__(self, config: DistanceConfig | None = None) -> None:
        self.config = config or DistanceConfig()

    # ============================================================
    # Helpers básicos
    # ============================================================

    @staticmethod
    def euclidean_series(
        x1: pd.Series,
        y1: pd.Series,
        x2: pd.Series,
        y2: pd.Series,
    ) -> pd.Series:
        return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    @staticmethod
    def _safe_divide(series: pd.Series, denom: pd.Series) -> pd.Series:
        denom = denom.replace(0, np.nan)
        return series / denom

    def _maybe_add_normalized(
        self,
        df: pd.DataFrame,
        col: str,
    ) -> pd.DataFrame:
        out = df.copy()

        if not self.config.normalize_by_body_scale:
            return out

        if "body_scale_px" not in out.columns:
            return out

        out[f"{col}_norm"] = self._safe_divide(out[col], out["body_scale_px"])
        return out

    # ============================================================
    # API genérica
    # ============================================================

    def add_pair_distance(
        self,
        df: pd.DataFrame,
        ax_col: str,
        ay_col: str,
        bx_col: str,
        by_col: str,
        output_col: str,
    ) -> pd.DataFrame:
        required = {ax_col, ay_col, bx_col, by_col}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame sem colunas obrigatórias para pair distance: {sorted(missing)}")

        out = df.copy()
        out[output_col] = self.euclidean_series(
            out[ax_col],
            out[ay_col],
            out[bx_col],
            out[by_col],
        )
        out = self._maybe_add_normalized(out, output_col)
        return out

    def add_point_to_center_distance(
        self,
        df: pd.DataFrame,
        point_x_col: str,
        point_y_col: str,
        center_x_col: str,
        center_y_col: str,
        output_col: str,
    ) -> pd.DataFrame:
        return self.add_pair_distance(
            df=df,
            ax_col=point_x_col,
            ay_col=point_y_col,
            bx_col=center_x_col,
            by_col=center_y_col,
            output_col=output_col,
        )

    # ============================================================
    # Distâncias do próprio corpo
    # ============================================================

    def add_body_width_distances(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        out = self.add_pair_distance(
            out,
            "left_shoulder_x", "left_shoulder_y",
            "right_shoulder_x", "right_shoulder_y",
            "shoulder_width_px",
        )

        out = self.add_pair_distance(
            out,
            "left_hip_x", "left_hip_y",
            "right_hip_x", "right_hip_y",
            "hip_width_px",
        )

        if {"left_ankle_x", "left_ankle_y", "right_ankle_x", "right_ankle_y"}.issubset(out.columns):
            out = self.add_pair_distance(
                out,
                "left_ankle_x", "left_ankle_y",
                "right_ankle_x", "right_ankle_y",
                "stance_width_px",
            )

        return out

    def add_head_torso_distances(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        out = self.add_pair_distance(
            out,
            "head_x", "head_y",
            "torso_center_x", "torso_center_y",
            "head_to_torso_distance_px",
        )

        out["head_to_torso_dx"] = out["head_x"] - out["torso_center_x"]
        out["head_to_torso_dy"] = out["head_y"] - out["torso_center_y"]
        out["abs_head_to_torso_dx"] = out["head_to_torso_dx"].abs()
        out["abs_head_to_torso_dy"] = out["head_to_torso_dy"].abs()

        if self.config.normalize_by_body_scale and "body_scale_px" in out.columns:
            out["head_to_torso_dx_norm"] = self._safe_divide(out["head_to_torso_dx"], out["body_scale_px"])
            out["head_to_torso_dy_norm"] = self._safe_divide(out["head_to_torso_dy"], out["body_scale_px"])
            out["abs_head_to_torso_dx_norm"] = self._safe_divide(out["abs_head_to_torso_dx"], out["body_scale_px"])
            out["abs_head_to_torso_dy_norm"] = self._safe_divide(out["abs_head_to_torso_dy"], out["body_scale_px"])

        return out

    def add_arm_distances(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        # extensão total do braço
        out = self.add_pair_distance(
            out,
            "left_shoulder_x", "left_shoulder_y",
            "left_wrist_x", "left_wrist_y",
            "left_arm_extension_px",
        )
        out = self.add_pair_distance(
            out,
            "right_shoulder_x", "right_shoulder_y",
            "right_wrist_x", "right_wrist_y",
            "right_arm_extension_px",
        )

        # antebraço
        out = self.add_pair_distance(
            out,
            "left_elbow_x", "left_elbow_y",
            "left_wrist_x", "left_wrist_y",
            "left_forearm_length_px",
        )
        out = self.add_pair_distance(
            out,
            "right_elbow_x", "right_elbow_y",
            "right_wrist_x", "right_wrist_y",
            "right_forearm_length_px",
        )

        # braço superior
        out = self.add_pair_distance(
            out,
            "left_shoulder_x", "left_shoulder_y",
            "left_elbow_x", "left_elbow_y",
            "left_upperarm_length_px",
        )
        out = self.add_pair_distance(
            out,
            "right_shoulder_x", "right_shoulder_y",
            "right_elbow_x", "right_elbow_y",
            "right_upperarm_length_px",
        )

        out["max_arm_extension_px"] = out[
            ["left_arm_extension_px", "right_arm_extension_px"]
        ].max(axis=1, skipna=True)

        out["min_arm_extension_px"] = out[
            ["left_arm_extension_px", "right_arm_extension_px"]
        ].min(axis=1, skipna=True)

        return out

    def add_wrist_to_head_distances(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        out = self.add_pair_distance(
            out,
            "left_wrist_x", "left_wrist_y",
            "head_x", "head_y",
            "left_wrist_to_own_head_px",
        )
        out = self.add_pair_distance(
            out,
            "right_wrist_x", "right_wrist_y",
            "head_x", "head_y",
            "right_wrist_to_own_head_px",
        )

        out["min_wrist_to_own_head_px"] = out[
            ["left_wrist_to_own_head_px", "right_wrist_to_own_head_px"]
        ].min(axis=1, skipna=True)

        return out

    # ============================================================
    # Distâncias entre lutadores
    # ============================================================

    def add_opponent_distances(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        required = {
            "torso_center_x",
            "torso_center_y",
            "opponent_torso_center_x",
            "opponent_torso_center_y",
            "head_x",
            "head_y",
            "opponent_head_x",
            "opponent_head_y",
        }
        missing = required - set(out.columns)
        if missing:
            raise ValueError(f"DataFrame sem colunas obrigatórias para opponent distances: {sorted(missing)}")

        out = self.add_pair_distance(
            out,
            "torso_center_x", "torso_center_y",
            "opponent_torso_center_x", "opponent_torso_center_y",
            "distance_between_fighters_px",
        )

        out = self.add_pair_distance(
            out,
            "head_x", "head_y",
            "opponent_head_x", "opponent_head_y",
            "head_distance_between_fighters_px",
        )

        out["torso_dx_to_opponent_px"] = out["opponent_torso_center_x"] - out["torso_center_x"]
        out["torso_dy_to_opponent_px"] = out["opponent_torso_center_y"] - out["torso_center_y"]

        if self.config.normalize_by_body_scale and "body_scale_px" in out.columns:
            out["torso_dx_to_opponent_px_norm"] = self._safe_divide(
                out["torso_dx_to_opponent_px"], out["body_scale_px"]
            )
            out["torso_dy_to_opponent_px_norm"] = self._safe_divide(
                out["torso_dy_to_opponent_px"], out["body_scale_px"]
            )

        # Punhos até cabeça do oponente
        wrist_required = {
            "left_wrist_x",
            "left_wrist_y",
            "right_wrist_x",
            "right_wrist_y",
            "opponent_head_x",
            "opponent_head_y",
        }
        if wrist_required.issubset(out.columns):
            out = self.add_pair_distance(
                out,
                "left_wrist_x", "left_wrist_y",
                "opponent_head_x", "opponent_head_y",
                "left_wrist_to_opponent_head_px",
            )
            out = self.add_pair_distance(
                out,
                "right_wrist_x", "right_wrist_y",
                "opponent_head_x", "opponent_head_y",
                "right_wrist_to_opponent_head_px",
            )

            out["min_wrist_to_opponent_head_px"] = out[
                ["left_wrist_to_opponent_head_px", "right_wrist_to_opponent_head_px"]
            ].min(axis=1, skipna=True)

        return out

    # ============================================================
    # Pipeline resumido
    # ============================================================

    def add_all_basic_distances(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        out = self.add_body_width_distances(out)

        if {"head_x", "head_y", "torso_center_x", "torso_center_y"}.issubset(out.columns):
            out = self.add_head_torso_distances(out)

        arm_required = {
            "left_shoulder_x", "left_shoulder_y", "left_wrist_x", "left_wrist_y",
            "right_shoulder_x", "right_shoulder_y", "right_wrist_x", "right_wrist_y",
            "left_elbow_x", "left_elbow_y",
            "right_elbow_x", "right_elbow_y",
        }
        if arm_required.issubset(out.columns):
            out = self.add_arm_distances(out)

        wrist_head_required = {
            "left_wrist_x", "left_wrist_y",
            "right_wrist_x", "right_wrist_y",
            "head_x", "head_y",
        }
        if wrist_head_required.issubset(out.columns):
            out = self.add_wrist_to_head_distances(out)

        opponent_required = {
            "torso_center_x",
            "torso_center_y",
            "opponent_torso_center_x",
            "opponent_torso_center_y",
            "head_x",
            "head_y",
            "opponent_head_x",
            "opponent_head_y",
        }
        if opponent_required.issubset(out.columns):
            out = self.add_opponent_distances(out)

        return out


# ============================================================
# Funções utilitárias simples
# ============================================================

def euclidean_series(
    x1: pd.Series,
    y1: pd.Series,
    x2: pd.Series,
    y2: pd.Series,
) -> pd.Series:
    return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def add_all_basic_distances(
    df: pd.DataFrame,
    normalize_by_body_scale: bool = False,
) -> pd.DataFrame:
    builder = DistanceBuilder(
        DistanceConfig(normalize_by_body_scale=normalize_by_body_scale)
    )
    return builder.add_all_basic_distances(df)