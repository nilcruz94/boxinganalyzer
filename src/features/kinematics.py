from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class KinematicsConfig:
    smoothing_window: int = 3
    min_periods: int = 1
    fps: float = 30.0


class KinematicsBuilder:
    """
    Utilitário para cálculo de cinemática em séries temporais por lutador.

    Este módulo ajuda a calcular:
    - deslocamento em x e y;
    - velocidade em px/frame e px/s;
    - aceleração em px/frame² e px/s²;
    - movimento lateral e vertical absolutos;
    - distâncias temporais entre pontos.

    Foi pensado para ser reutilizado em:
    - feature_builder.py
    - heuristics.py
    - futuros modelos de treino
    """

    def __init__(self, config: KinematicsConfig | None = None) -> None:
        self.config = config or KinematicsConfig()
        self.fps = float(self.config.fps) if self.config.fps > 0 else 30.0

    # ============================================================
    # Helpers internos
    # ============================================================

    def _smooth_series(self, series: pd.Series) -> pd.Series:
        window = max(1, int(self.config.smoothing_window))
        min_periods = max(1, int(self.config.min_periods))

        if window <= 1:
            return series.astype(float)

        return (
            series.astype(float)
            .rolling(window=window, min_periods=min_periods, center=False)
            .mean()
        )

    def _grouped_smooth(self, df: pd.DataFrame, col: str, group_col: str = "fighter_id") -> pd.Series:
        return df.groupby(group_col)[col].transform(self._smooth_series)

    def _grouped_diff(self, series: pd.Series, group_ids: pd.Series) -> pd.Series:
        return series.groupby(group_ids).diff()

    @staticmethod
    def _euclidean(dx: pd.Series, dy: pd.Series) -> pd.Series:
        return np.sqrt((dx ** 2) + (dy ** 2))

    # ============================================================
    # API principal
    # ============================================================

    def add_xy_kinematics(
        self,
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        prefix: str,
        group_col: str = "fighter_id",
    ) -> pd.DataFrame:
        """
        Adiciona cinemática de um ponto 2D:
        - {prefix}_dx_px
        - {prefix}_dy_px
        - {prefix}_speed_px
        - {prefix}_speed_px_s
        - {prefix}_accel_px
        - {prefix}_accel_px_s2
        - {prefix}_lateral_movement_px
        - {prefix}_vertical_movement_px
        """
        required = {x_col, y_col, group_col}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame sem colunas obrigatórias para kinematics: {sorted(missing)}")

        out = df.copy()

        x_s = self._grouped_smooth(out, x_col, group_col=group_col)
        y_s = self._grouped_smooth(out, y_col, group_col=group_col)

        dx = self._grouped_diff(x_s, out[group_col])
        dy = self._grouped_diff(y_s, out[group_col])

        speed_px = self._euclidean(dx, dy)
        accel_px = speed_px.groupby(out[group_col]).diff()

        out[f"{prefix}_dx_px"] = dx
        out[f"{prefix}_dy_px"] = dy
        out[f"{prefix}_speed_px"] = speed_px
        out[f"{prefix}_speed_px_s"] = speed_px * self.fps

        out[f"{prefix}_accel_px"] = accel_px
        out[f"{prefix}_accel_px_s2"] = accel_px * self.fps

        out[f"{prefix}_lateral_movement_px"] = dx.abs()
        out[f"{prefix}_vertical_movement_px"] = dy.abs()

        return out

    def add_distance_kinematics(
        self,
        df: pd.DataFrame,
        distance_col: str,
        prefix: str,
        group_col: str = "fighter_id",
    ) -> pd.DataFrame:
        """
        Adiciona cinemática para uma série de distância já calculada:
        - {prefix}_ddist_px
        - {prefix}_speed_px
        - {prefix}_speed_px_s
        - {prefix}_accel_px
        - {prefix}_accel_px_s2
        """
        required = {distance_col, group_col}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame sem colunas obrigatórias para distance kinematics: {sorted(missing)}")

        out = df.copy()

        dist_s = self._grouped_smooth(out, distance_col, group_col=group_col)
        ddist = self._grouped_diff(dist_s, out[group_col])
        speed_px = ddist.abs()
        accel_px = speed_px.groupby(out[group_col]).diff()

        out[f"{prefix}_ddist_px"] = ddist
        out[f"{prefix}_speed_px"] = speed_px
        out[f"{prefix}_speed_px_s"] = speed_px * self.fps
        out[f"{prefix}_accel_px"] = accel_px
        out[f"{prefix}_accel_px_s2"] = accel_px * self.fps

        return out

    def add_relative_xy_kinematics(
        self,
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        ref_x_col: str,
        ref_y_col: str,
        prefix: str,
    ) -> pd.DataFrame:
        """
        Calcula movimento relativo a um ponto de referência no mesmo frame.
        Exemplo:
        - punho relativo ao tronco
        - cabeça relativa ao tronco
        """
        required = {x_col, y_col, ref_x_col, ref_y_col}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame sem colunas obrigatórias para relative kinematics: {sorted(missing)}")

        out = df.copy()

        out[f"{prefix}_rel_x_px"] = out[x_col] - out[ref_x_col]
        out[f"{prefix}_rel_y_px"] = out[y_col] - out[ref_y_col]
        out[f"{prefix}_rel_dist_px"] = np.sqrt(
            (out[f"{prefix}_rel_x_px"] ** 2) + (out[f"{prefix}_rel_y_px"] ** 2)
        )

        return out

    # ============================================================
    # Helpers geométricos utilitários
    # ============================================================

    @staticmethod
    def euclidean_series(
        x1: pd.Series,
        y1: pd.Series,
        x2: pd.Series,
        y2: pd.Series,
    ) -> pd.Series:
        return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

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
        return out


# ============================================================
# Funções simples de conveniência
# ============================================================

def add_xy_kinematics(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    prefix: str,
    group_col: str = "fighter_id",
    smoothing_window: int = 3,
    fps: float = 30.0,
) -> pd.DataFrame:
    builder = KinematicsBuilder(
        KinematicsConfig(
            smoothing_window=smoothing_window,
            fps=fps,
        )
    )
    return builder.add_xy_kinematics(
        df=df,
        x_col=x_col,
        y_col=y_col,
        prefix=prefix,
        group_col=group_col,
    )


def add_distance_kinematics(
    df: pd.DataFrame,
    distance_col: str,
    prefix: str,
    group_col: str = "fighter_id",
    smoothing_window: int = 3,
    fps: float = 30.0,
) -> pd.DataFrame:
    builder = KinematicsBuilder(
        KinematicsConfig(
            smoothing_window=smoothing_window,
            fps=fps,
        )
    )
    return builder.add_distance_kinematics(
        df=df,
        distance_col=distance_col,
        prefix=prefix,
        group_col=group_col,
    )