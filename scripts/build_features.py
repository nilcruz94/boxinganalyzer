from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import pandas as pd

from src.core.paths import PROCESSED_DIR, ensure_project_dirs
from src.features.feature_builder import FeatureBuilder, FeatureBuilderConfig


def build_default_output_path(input_csv: Path) -> Path:
    video_stem = input_csv.stem.replace("_pose", "")
    return PROCESSED_DIR / "features" / f"{video_stem}_features.csv"


def main():
    parser = argparse.ArgumentParser(
        description="Gera features a partir do CSV de pose."
    )
    parser.add_argument("--input", required=True, help="Caminho do CSV de pose")
    parser.add_argument("--output", required=False, help="Caminho do CSV de saída")
    parser.add_argument("--fps", type=float, default=30.0, help="FPS do vídeo")
    parser.add_argument(
        "--visibility-threshold",
        type=float,
        default=0.35,
        help="Threshold de visibility usado nas features",
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=3,
        help="Janela de suavização temporal",
    )
    parser.add_argument(
        "--min-track-rows",
        type=int,
        default=3,
        help="Mínimo de frames por lutador para derivadas temporais úteis",
    )
    parser.add_argument(
        "--temporal-window",
        type=int,
        default=5,
        help="Janela para rolling stats temporais",
    )
    args = parser.parse_args()

    ensure_project_dirs()

    input_csv = Path(args.input)
    if not input_csv.exists():
        raise FileNotFoundError(f"CSV de pose não encontrado: {input_csv}")

    output_csv = Path(args.output) if args.output else build_default_output_path(input_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    config = FeatureBuilderConfig(
        visibility_threshold=float(args.visibility_threshold),
        smoothing_window=int(args.smoothing_window),
        min_track_rows=int(args.min_track_rows),
        temporal_window=int(args.temporal_window),
    )

    builder = FeatureBuilder(
        fps=float(args.fps),
        config=config,
    )

    features_df = builder.build_from_pose_csv(input_csv)
    builder.save_features_csv(features_df, output_csv)

    print("\nFeatures geradas com sucesso.")
    print(f"Entrada: {input_csv}")
    print(f"Saída: {output_csv}")
    print(f"Linhas: {len(features_df)}")
    print(f"Colunas: {len(features_df.columns)}")

    if features_df.empty:
        print("\nAviso: o DataFrame de features ficou vazio.")
        return

    preview_cols = [
        "frame",
        "fighter_id",
        "track_id",
        "torso_center_x",
        "torso_center_y",
        "head_x",
        "head_y",
        "left_wrist_speed_px",
        "right_wrist_speed_px",
        "active_side",
        "active_wrist_speed_px",
        "active_arm_extension_px",
        "active_wrist_to_opponent_head_px",
        "left_elbow_angle_deg",
        "right_elbow_angle_deg",
        "min_knee_angle_deg",
        "distance_between_fighters_px",
        "mean_visibility",
        "visible_landmark_count",
        "pose_quality_flag",
    ]
    existing_preview_cols = [c for c in preview_cols if c in features_df.columns]

    if existing_preview_cols:
        print("\nPrévia:")
        print(features_df[existing_preview_cols].head(12).to_string(index=False))

    numeric_summary_cols = [
        "left_wrist_speed_px",
        "right_wrist_speed_px",
        "active_wrist_speed_px",
        "head_vertical_movement_px",
        "head_lateral_movement_px",
        "torso_vertical_movement_px",
        "distance_between_fighters_px",
        "active_wrist_to_opponent_head_px",
        "mean_visibility",
    ]
    existing_numeric_summary_cols = [
        c for c in numeric_summary_cols
        if c in features_df.columns and pd.api.types.is_numeric_dtype(features_df[c])
    ]

    if existing_numeric_summary_cols:
        print("\nResumo numérico:")
        summary = features_df[existing_numeric_summary_cols].describe().round(3)
        print(summary.to_string())

    if "pose_quality_flag" in features_df.columns:
        print("\nContagem por pose_quality_flag:")
        print(features_df["pose_quality_flag"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()