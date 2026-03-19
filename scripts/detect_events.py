from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import pandas as pd

from src.actions.heuristics import BoxingHeuristicDetector, HeuristicConfig
from src.core.paths import ensure_project_dirs


def build_default_output_paths(input_features_csv: Path) -> tuple[Path, Path]:
    """
    Define caminhos padrão de saída a partir do nome do CSV de features.
    Exemplo:
        luta_001_features.csv
    gera:
        luta_001_events.csv
        luta_001_event_frames.csv
    """
    video_stem = input_features_csv.stem.replace("_features", "")
    output_dir = PROJECT_ROOT / "data" / "outputs" / "csv"
    events_csv = output_dir / f"{video_stem}_events.csv"
    frame_level_csv = output_dir / f"{video_stem}_event_frames.csv"
    return events_csv, frame_level_csv


def validate_input_columns(features_df: pd.DataFrame) -> None:
    """
    Validação mínima para evitar erro silencioso.
    """
    required_cols = {"frame", "fighter_id"}
    missing = required_cols - set(features_df.columns)
    if missing:
        raise ValueError(
            f"CSV de features sem colunas obrigatórias mínimas: {sorted(missing)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detecta eventos heurísticos (jab, slip, duck) a partir do CSV de features."
    )
    parser.add_argument("--input", required=True, help="Caminho do CSV de features")
    parser.add_argument(
        "--output",
        required=False,
        help="Caminho do CSV final de eventos. Se omitido, usa data/outputs/csv/{video}_events.csv",
    )
    parser.add_argument(
        "--frame-level-output",
        required=False,
        help="Caminho do CSV frame-level com scores e flags. Se omitido, usa data/outputs/csv/{video}_event_frames.csv",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="FPS do vídeo. Ex.: 24 para luta_001.mp4",
    )
    parser.add_argument(
        "--max-frame-gap",
        type=int,
        default=2,
        help="Máximo de frames de intervalo para agrupar um mesmo evento",
    )
    parser.add_argument(
        "--save-frame-level",
        action="store_true",
        help=(
            "Compatibilidade com versões antigas. "
            "Nesta versão o frame-level já é salvo por padrão."
        ),
    )
    args = parser.parse_args()

    ensure_project_dirs()

    input_csv = Path(args.input)
    if not input_csv.exists():
        raise FileNotFoundError(f"CSV de features não encontrado: {input_csv}")

    default_events_csv, default_frame_level_csv = build_default_output_paths(input_csv)

    output_events_csv = Path(args.output) if args.output else default_events_csv
    output_frame_level_csv = (
        Path(args.frame_level_output)
        if args.frame_level_output
        else default_frame_level_csv
    )

    output_events_csv.parent.mkdir(parents=True, exist_ok=True)
    output_frame_level_csv.parent.mkdir(parents=True, exist_ok=True)

    features_df = pd.read_csv(input_csv)
    validate_input_columns(features_df)

    if features_df.empty:
        print("\nCSV de features está vazio.")
        print(f"Entrada: {input_csv}")

        empty_events_df = pd.DataFrame(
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
        empty_frame_level_df = features_df.copy()

        empty_events_df.to_csv(output_events_csv, index=False)
        empty_frame_level_df.to_csv(output_frame_level_csv, index=False)

        print(f"Eventos vazios salvos em: {output_events_csv}")
        print(f"Frame-level vazio salvo em: {output_frame_level_csv}")
        return

    detector = BoxingHeuristicDetector(
        config=HeuristicConfig(
            fps=args.fps,
            max_frame_gap=args.max_frame_gap,
        )
    )

    frame_level_df, events_df = detector.detect_events(features_df)

    # Salva sempre os dois arquivos
    events_df.to_csv(output_events_csv, index=False)
    frame_level_df.to_csv(output_frame_level_csv, index=False)

    print("\nDetecção heurística concluída.")
    print(f"Entrada: {input_csv}")
    print(f"Eventos: {output_events_csv}")
    print(f"Linhas de eventos: {len(events_df)}")
    print(f"Frame-level: {output_frame_level_csv}")
    print(f"Linhas frame-level: {len(frame_level_df)}")

    if not events_df.empty and "event_type" in events_df.columns:
        print("\nContagem por tipo:")
        print(events_df["event_type"].value_counts().to_string())

        preview_cols = [
            "fighter_id",
            "event_type",
            "start_frame",
            "end_frame",
            "peak_frame",
            "duration_frames",
            "score_max",
            "confidence",
            "notes",
        ]
        preview_cols = [c for c in preview_cols if c in events_df.columns]

        if preview_cols:
            print("\nPrévia dos eventos:")
            print(events_df[preview_cols].head(15).to_string(index=False))
    else:
        print("\nNenhum evento heurístico foi detectado com os thresholds atuais.")

    if not frame_level_df.empty:
        candidate_cols = [
            "frame",
            "fighter_id",
            "jab_candidate",
            "jab_score",
            "slip_candidate",
            "slip_score",
            "duck_candidate",
            "duck_score",
            "pose_quality_flag",
        ]
        candidate_cols = [c for c in candidate_cols if c in frame_level_df.columns]

        if candidate_cols:
            print("\nPrévia frame-level:")
            print(frame_level_df[candidate_cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()