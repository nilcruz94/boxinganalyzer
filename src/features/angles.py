from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class AngleConfig:
    degrees: bool = True


class AngleBuilder:
    """
    Utilitário para cálculo de ângulos em features de pose.

    Pensado para boxe:
    - cotovelos;
    - joelhos;
    - inclinação do tronco;
    - orientação de braços em relação ao tronco.

    Pode ser usado tanto dentro do feature_builder.py quanto isoladamente.
    """

    def __init__(self, config: AngleConfig | None = None) -> None:
        self.config = config or AngleConfig()

    # ============================================================
    # Helpers matemáticos
    # ============================================================

    def _to_output_unit(self, angle_rad: float) -> float:
        if pd.isna(angle_rad):
            return np.nan
        if self.config.degrees:
            return float(np.degrees(angle_rad))
        return float(angle_rad)

    @staticmethod
    def _has_nan(*values: float) -> bool:
        return any(pd.isna(v) for v in values)

    def angle_3pts(
        self,
        ax: float,
        ay: float,
        bx: float,
        by: float,
        cx: float,
        cy: float,
    ) -> float:
        """
        Ângulo ABC em graus (ou radianos, conforme config).
        """
        if self._has_nan(ax, ay, bx, by, cx, cy):
            return np.nan

        ba = np.array([ax - bx, ay - by], dtype=float)
        bc = np.array([cx - bx, cy - by], dtype=float)

        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)

        if norm_ba == 0 or norm_bc == 0:
            return np.nan

        cos_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)

        angle_rad = np.arccos(cos_angle)
        return self._to_output_unit(angle_rad)

    def angle_of_vector(
        self,
        dx: float,
        dy: float,
    ) -> float:
        """
        Ângulo de um vetor em relação ao eixo X.
        """
        if self._has_nan(dx, dy):
            return np.nan

        angle_rad = np.arctan2(dy, dx)
        return self._to_output_unit(angle_rad)

    def angle_between_vectors(
        self,
        v1x: float,
        v1y: float,
        v2x: float,
        v2y: float,
    ) -> float:
        """
        Ângulo entre dois vetores.
        """
        if self._has_nan(v1x, v1y, v2x, v2y):
            return np.nan

        v1 = np.array([v1x, v1y], dtype=float)
        v2 = np.array([v2x, v2y], dtype=float)

        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)

        if norm_v1 == 0 or norm_v2 == 0:
            return np.nan

        cos_angle = np.dot(v1, v2) / (norm_v1 * norm_v2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)

        angle_rad = np.arccos(cos_angle)
        return self._to_output_unit(angle_rad)

    # ============================================================
    # Métodos de DataFrame
    # ============================================================

    def compute_angle_column(
        self,
        df: pd.DataFrame,
        a_prefix: str,
        b_prefix: str,
        c_prefix: str,
    ) -> pd.Series:
        """
        Calcula coluna de ângulo usando pontos A, B, C.
        """
        required = {
            f"{a_prefix}_x", f"{a_prefix}_y",
            f"{b_prefix}_x", f"{b_prefix}_y",
            f"{c_prefix}_x", f"{c_prefix}_y",
        }
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame sem colunas obrigatórias para ângulo: {sorted(missing)}")

        return df.apply(
            lambda row: self.angle_3pts(
                row[f"{a_prefix}_x"],
                row[f"{a_prefix}_y"],
                row[f"{b_prefix}_x"],
                row[f"{b_prefix}_y"],
                row[f"{c_prefix}_x"],
                row[f"{c_prefix}_y"],
            ),
            axis=1,
        )

    def compute_vector_angle_column(
        self,
        df: pd.DataFrame,
        start_prefix: str,
        end_prefix: str,
    ) -> pd.Series:
        """
        Ângulo do vetor start -> end.
        """
        required = {
            f"{start_prefix}_x", f"{start_prefix}_y",
            f"{end_prefix}_x", f"{end_prefix}_y",
        }
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame sem colunas obrigatórias para vector angle: {sorted(missing)}")

        return df.apply(
            lambda row: self.angle_of_vector(
                row[f"{end_prefix}_x"] - row[f"{start_prefix}_x"],
                row[f"{end_prefix}_y"] - row[f"{start_prefix}_y"],
            ),
            axis=1,
        )

    def add_elbow_angles(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        out["left_elbow_angle_deg"] = self.compute_angle_column(
            out, "left_shoulder", "left_elbow", "left_wrist"
        )
        out["right_elbow_angle_deg"] = self.compute_angle_column(
            out, "right_shoulder", "right_elbow", "right_wrist"
        )

        out["min_elbow_angle_deg"] = out[
            ["left_elbow_angle_deg", "right_elbow_angle_deg"]
        ].min(axis=1, skipna=True)
        out["max_elbow_angle_deg"] = out[
            ["left_elbow_angle_deg", "right_elbow_angle_deg"]
        ].max(axis=1, skipna=True)

        return out

    def add_knee_angles(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        out["left_knee_angle_deg"] = self.compute_angle_column(
            out, "left_hip", "left_knee", "left_ankle"
        )
        out["right_knee_angle_deg"] = self.compute_angle_column(
            out, "right_hip", "right_knee", "right_ankle"
        )

        out["min_knee_angle_deg"] = out[
            ["left_knee_angle_deg", "right_knee_angle_deg"]
        ].min(axis=1, skipna=True)
        out["max_knee_angle_deg"] = out[
            ["left_knee_angle_deg", "right_knee_angle_deg"]
        ].max(axis=1, skipna=True)

        return out

    def add_torso_angles(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        required = {
            "shoulder_center_x",
            "shoulder_center_y",
            "hip_center_x",
            "hip_center_y",
        }
        missing = required - set(out.columns)
        if missing:
            raise ValueError(f"DataFrame sem colunas obrigatórias para torso angles: {sorted(missing)}")

        # Ângulo do vetor hip -> shoulder
        out["torso_tilt_deg"] = out.apply(
            lambda row: self.angle_of_vector(
                row["shoulder_center_x"] - row["hip_center_x"],
                row["shoulder_center_y"] - row["hip_center_y"],
            ),
            axis=1,
        )

        # Inclinação absoluta em relação ao eixo vertical
        # quanto menor, mais “reto”; quanto maior, mais inclinado
        out["torso_vertical_reference_deg"] = out.apply(
            lambda row: self.angle_between_vectors(
                row["shoulder_center_x"] - row["hip_center_x"],
                row["shoulder_center_y"] - row["hip_center_y"],
                0.0,
                -1.0,
            ),
            axis=1,
        )

        return out

    def add_arm_direction_angles(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        out["left_arm_direction_deg"] = self.compute_vector_angle_column(
            out, "left_shoulder", "left_wrist"
        )
        out["right_arm_direction_deg"] = self.compute_vector_angle_column(
            out, "right_shoulder", "right_wrist"
        )

        out["left_forearm_direction_deg"] = self.compute_vector_angle_column(
            out, "left_elbow", "left_wrist"
        )
        out["right_forearm_direction_deg"] = self.compute_vector_angle_column(
            out, "right_elbow", "right_wrist"
        )

        return out

    def add_all_basic_angles(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out = self.add_elbow_angles(out)
        out = self.add_knee_angles(out)
        out = self.add_torso_angles(out)
        out = self.add_arm_direction_angles(out)
        return out


# ============================================================
# Funções utilitárias simples
# ============================================================

def angle_3pts(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
) -> float:
    builder = AngleBuilder()
    return builder.angle_3pts(ax, ay, bx, by, cx, cy)


def add_all_basic_angles(df: pd.DataFrame) -> pd.DataFrame:
    builder = AngleBuilder()
    return builder.add_all_basic_angles(df)