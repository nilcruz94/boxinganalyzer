from __future__ import annotations

from pathlib import Path
import sys

print("ARQUIVO run_tracking.py carregado")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import cv2
import pandas as pd
from tqdm import tqdm

from src.core.paths import (
    ANNOTATED_VIDEOS_DIR,
    TRACKED_DIR,
    ensure_project_dirs,
)
from src.core.logger import get_logger
from src.io.video_reader import get_video_info, iter_video_frames
from src.io.video_writer import SimpleVideoWriter
from src.detection.detector import FighterDetector
from src.detection.tracker import BoxingTracker


logger = get_logger("run_tracking")


def draw_tracks(frame, tracked_rows: list[dict]) -> None:
    fighter_colors = {
        1: (255, 0, 0),   # azul em BGR
        2: (0, 0, 255),   # vermelho em BGR
    }

    for row in tracked_rows:
        fighter_id = int(row["fighter_id"])
        color = fighter_colors.get(fighter_id, (0, 255, 255))

        x1 = int(row["x1"])
        y1 = int(row["y1"])
        x2 = int(row["x2"])
        y2 = int(row["y2"])

        conf = float(row.get("confidence", 0.0))
        boxing_score = float(row.get("boxing_score", 0.0))
        candidate_score = float(row.get("candidate_score", 0.0))
        track_id = row.get("track_id")

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        line1 = f"Fighter {fighter_id}"
        if track_id is not None and pd.notna(track_id):
            line1 += f" | track={int(track_id)}"

        line2 = f"conf={conf:.2f} | box={boxing_score:.2f} | pick={candidate_score:.2f}"

        text_y1 = max(25, y1 - 28)
        text_y2 = max(45, y1 - 8)

        cv2.putText(
            frame,
            line1,
            (x1, text_y1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line2,
            (x1, text_y2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            2,
            cv2.LINE_AA,
        )


def draw_debug_overlay(
    frame,
    frame_index: int,
    raw_detection_count: int,
    tracked_count: int,
    tracked_total_so_far: int,
    total_raw_detections_so_far: int,
) -> None:
    cv2.putText(
        frame,
        f"Frame: {frame_index}",
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Deteccoes brutas no frame: {raw_detection_count}",
        (20, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Lutadores rastreados no frame: {tracked_count}",
        (20, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Linhas acumuladas no CSV: {tracked_total_so_far}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Deteccoes brutas acumuladas: {total_raw_detections_so_far}",
        (20, 148),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )


def build_default_paths(input_video: Path) -> tuple[Path, Path]:
    video_stem = input_video.stem
    output_csv = TRACKED_DIR / f"{video_stem}_tracks.csv"
    output_video = ANNOTATED_VIDEOS_DIR / f"{video_stem}_tracking.mp4"
    return output_csv, output_video


def finalize_tracking_dataframe(all_rows: list[dict]) -> pd.DataFrame:
    columns = [
        "frame",
        "fighter_id",
        "track_id",
        "x1",
        "y1",
        "x2",
        "y2",
        "confidence",
        "class_id",
        "boxing_score",
        "candidate_score",
    ]

    df = pd.DataFrame(all_rows)

    if df.empty:
        return pd.DataFrame(columns=columns)

    for col in columns:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[columns]

    int_columns = ["frame", "fighter_id", "x1", "y1", "x2", "y2", "class_id"]
    float_columns = ["confidence", "boxing_score", "candidate_score"]

    for col in int_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # track_id pode ser nulo
    df["track_id"] = pd.to_numeric(df["track_id"], errors="coerce").astype("Int64")

    for col in float_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)

    df = df.sort_values(
        by=["frame", "fighter_id", "candidate_score", "confidence"],
        ascending=[True, True, False, False],
    )

    # manter uma linha por frame/fighter_id
    df = df.drop_duplicates(subset=["frame", "fighter_id"], keep="first")
    df = df.reset_index(drop=True)
    return df


def main():
    print("main() iniciou")

    parser = argparse.ArgumentParser(description="Roda detecção + tracking em um vídeo.")
    parser.add_argument("--input", required=True, help="Caminho do vídeo de entrada")
    parser.add_argument("--output-csv", default=None, help="Caminho do CSV de tracking")
    parser.add_argument("--output-video", default=None, help="Caminho do vídeo anotado")
    parser.add_argument("--model", default="yolov8n.pt", help="Modelo YOLO, ex.: yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold do detector")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU threshold do detector")
    parser.add_argument("--device", default=None, help="Ex.: cpu, 0, cuda:0")
    parser.add_argument("--max-fighters", type=int, default=2, help="Máximo de lutadores")
    parser.add_argument("--no-video", action="store_true", help="Se informado, não salva vídeo anotado")
    args = parser.parse_args()

    print("args parseados:", args)

    ensure_project_dirs()
    print("ensure_project_dirs() ok")

    input_video = Path(args.input)
    print("input_video =", input_video)

    if not input_video.exists():
        raise FileNotFoundError(f"Vídeo não encontrado: {input_video}")

    default_csv, default_video = build_default_paths(input_video)
    print("default_csv =", default_csv)
    print("default_video =", default_video)

    output_csv = Path(args.output_csv) if args.output_csv else default_csv
    output_video = Path(args.output_video) if args.output_video else default_video

    print("output_csv =", output_csv)
    print("output_video =", output_video)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_video.parent.mkdir(parents=True, exist_ok=True)

    info = get_video_info(input_video)
    print("video info =", info)

    logger.info(f"Vídeo de entrada: {input_video}")
    logger.info(
        f"FPS={info['fps']:.2f} | RES={info['width']}x{info['height']} | FRAMES={info['frame_count']}"
    )

    detector = FighterDetector(
        model_path=args.model,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
    )
    print("detector criado")

    tracker = BoxingTracker(max_fighters=args.max_fighters)
    print("tracker criado")

    writer = None
    if not args.no_video:
        writer = SimpleVideoWriter(
            output_path=output_video,
            fps=info["fps"] if info["fps"] > 0 else 30,
            width=info["width"],
            height=info["height"],
        )
        print("writer criado")
    else:
        print("writer desabilitado (--no-video)")

    all_rows: list[dict] = []

    frames_with_any_detection = 0
    frames_with_tracked_fighters = 0
    total_raw_detections = 0
    max_tracked_in_frame = 0
    failed_frames = 0

    print("entrando no loop de frames")

    try:
        for frame_index, frame in tqdm(
            iter_video_frames(input_video),
            total=info["frame_count"],
            desc="Tracking",
        ):
            try:
                detections = detector.track_frame(frame, persist=True)
            except Exception as exc:
                failed_frames += 1
                logger.warning(f"Falha na detecção/tracking no frame={frame_index}: {exc}")
                print(f"Falha na detecção/tracking no frame={frame_index}: {exc}")
                detections = []

            raw_detection_count = len(detections)
            total_raw_detections += raw_detection_count

            if raw_detection_count > 0:
                frames_with_any_detection += 1

            tracked_rows = tracker.update(frame_index, detections)

            tracked_count = len(tracked_rows)
            if tracked_count > 0:
                frames_with_tracked_fighters += 1

            max_tracked_in_frame = max(max_tracked_in_frame, tracked_count)
            all_rows.extend(tracked_rows)

            if writer is not None:
                draw_tracks(frame, tracked_rows)
                draw_debug_overlay(
                    frame=frame,
                    frame_index=frame_index,
                    raw_detection_count=raw_detection_count,
                    tracked_count=tracked_count,
                    tracked_total_so_far=len(all_rows),
                    total_raw_detections_so_far=total_raw_detections,
                )
                writer.write(frame)

    finally:
        if writer is not None:
            writer.release()
            print("writer liberado")

    print("saindo do loop, montando dataframe")
    df = finalize_tracking_dataframe(all_rows)
    df.to_csv(output_csv, index=False)

    logger.info(f"CSV salvo em: {output_csv}")
    if writer is not None:
        logger.info(f"Vídeo anotado salvo em: {output_video}")

    print("\nTracking concluído.")
    print(f"CSV: {output_csv}")
    if writer is not None:
        print(f"Vídeo: {output_video}")

    print(f"Total de linhas no CSV: {len(df)}")
    print(f"Frames com alguma detecção: {frames_with_any_detection}")
    print(f"Frames com lutadores rastreados: {frames_with_tracked_fighters}")
    print(f"Total de deteções brutas: {total_raw_detections}")
    print(f"Máximo de lutadores rastreados em um frame: {max_tracked_in_frame}")
    print(f"Frames com falha interna de detecção: {failed_frames}")

    if info["frame_count"] > 0:
        detection_coverage = (frames_with_any_detection / info["frame_count"]) * 100.0
        tracking_coverage = (frames_with_tracked_fighters / info["frame_count"]) * 100.0
        print(f"Cobertura de detecção por frame: {detection_coverage:.2f}%")
        print(f"Cobertura de tracking por frame: {tracking_coverage:.2f}%")

    if not df.empty:
        print("\nPrévia do tracking salvo:")
        preview_cols = [
            "frame",
            "fighter_id",
            "track_id",
            "confidence",
            "boxing_score",
            "candidate_score",
            "x1",
            "y1",
            "x2",
            "y2",
        ]
        preview_cols = [c for c in preview_cols if c in df.columns]
        print(df[preview_cols].head(10).to_string(index=False))
    else:
        print("\nAviso: o CSV final ficou vazio.")

    print("\nContagem de linhas por fighter_id:")
    if not df.empty and "fighter_id" in df.columns:
        print(df["fighter_id"].value_counts().sort_index().to_string())
    else:
        print("Sem dados.")


print("Fim do arquivo, antes do __main__")

if __name__ == "__main__":
    print("Entrou no __main__")
    main()