from __future__ import annotations

from pathlib import Path
import sys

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
    """
    Desenha caixas e labels no frame.
    """

    fighter_colors = {
        1: (255, 0, 0),   # azul no OpenCV (BGR)
        2: (0, 0, 255),   # vermelho
    }

    for row in tracked_rows:
        fighter_id = row["fighter_id"]
        color = fighter_colors.get(fighter_id, (0, 255, 255))

        x1, y1, x2, y2 = row["x1"], row["y1"], row["x2"], row["y2"]
        conf = row["confidence"]
        track_id = row["track_id"]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"Fighter {fighter_id} | conf={conf:.2f}"
        if track_id is not None:
            label += f" | track={track_id}"

        text_y = max(25, y1 - 10)
        cv2.putText(
            frame,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )


def build_default_paths(input_video: Path) -> tuple[Path, Path]:
    video_stem = input_video.stem
    output_csv = TRACKED_DIR / f"{video_stem}_tracks.csv"
    output_video = ANNOTATED_VIDEOS_DIR / f"{video_stem}_tracking.mp4"
    return output_csv, output_video


def main():
    parser = argparse.ArgumentParser(description="Roda detecção + tracking em um vídeo.")
    parser.add_argument("--input", required=True, help="Caminho do vídeo de entrada")
    parser.add_argument("--output-csv", default=None, help="Caminho do CSV de tracking")
    parser.add_argument("--output-video", default=None, help="Caminho do vídeo anotado")
    parser.add_argument("--model", default="yolov8n.pt", help="Modelo YOLO, ex.: yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU threshold")
    parser.add_argument("--device", default=None, help="Ex.: cpu, 0, cuda:0")
    parser.add_argument("--max-fighters", type=int, default=2, help="Máximo de lutadores")
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Se informado, não salva vídeo anotado",
    )
    args = parser.parse_args()

    ensure_project_dirs()

    input_video = Path(args.input)
    if not input_video.exists():
        raise FileNotFoundError(f"Vídeo não encontrado: {input_video}")

    default_csv, default_video = build_default_paths(input_video)

    output_csv = Path(args.output_csv) if args.output_csv else default_csv
    output_video = Path(args.output_video) if args.output_video else default_video

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_video.parent.mkdir(parents=True, exist_ok=True)

    info = get_video_info(input_video)

    logger.info(f"Vídeo de entrada: {input_video}")
    logger.info(
        f"FPS={info['fps']:.2f} | RES={info['width']}x{info['height']} | "
        f"FRAMES={info['frame_count']}"
    )

    detector = FighterDetector(
        model_path=args.model,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
    )
    tracker = BoxingTracker(max_fighters=args.max_fighters)

    writer = None
    if not args.no_video:
        writer = SimpleVideoWriter(
            output_path=output_video,
            fps=info["fps"] if info["fps"] > 0 else 30,
            width=info["width"],
            height=info["height"],
        )

    all_rows: list[dict] = []

    for frame_index, frame in tqdm(
        iter_video_frames(input_video),
        total=info["frame_count"],
        desc="Tracking",
    ):
        detections = detector.track_frame(frame, persist=True)
        tracked_rows = tracker.update(frame_index, detections)

        all_rows.extend(tracked_rows)

        if writer is not None:
            draw_tracks(frame, tracked_rows)

            cv2.putText(
                frame,
                f"Frame: {frame_index}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            writer.write(frame)

    if writer is not None:
        writer.release()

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
    ]

    df = pd.DataFrame(all_rows, columns=columns)
    df.to_csv(output_csv, index=False)

    logger.info(f"CSV salvo em: {output_csv}")
    if writer is not None:
        logger.info(f"Vídeo anotado salvo em: {output_video}")

    print("\nTracking concluído.")
    print(f"CSV: {output_csv}")
    if writer is not None:
        print(f"Vídeo: {output_video}")
    print(f"Total de linhas no CSV: {len(df)}")


if __name__ == "__main__":
    main()