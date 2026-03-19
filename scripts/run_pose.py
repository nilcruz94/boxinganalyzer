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

from src.core.logger import get_logger
from src.core.paths import (
    ANNOTATED_VIDEOS_DIR,
    POSES_DIR,
    TRACKED_DIR,
    ensure_project_dirs,
)
from src.io.video_reader import get_video_info, iter_video_frames
from src.io.video_writer import SimpleVideoWriter
from src.pose.pose_estimator import FighterPoseEstimator


logger = get_logger("run_pose")


def build_default_paths(input_video: Path) -> tuple[Path, Path, Path]:
    video_stem = input_video.stem
    tracking_csv = TRACKED_DIR / f"{video_stem}_tracks.csv"
    output_pose_csv = POSES_DIR / f"{video_stem}_pose.csv"
    output_video = ANNOTATED_VIDEOS_DIR / f"{video_stem}_pose.mp4"
    return tracking_csv, output_pose_csv, output_video


def draw_bbox(frame, bbox_row: dict) -> None:
    fighter_colors = {
        1: (255, 0, 0),   # azul (BGR)
        2: (0, 0, 255),   # vermelho
    }

    fighter_id = int(bbox_row["fighter_id"])
    color = fighter_colors.get(fighter_id, (0, 255, 255))

    x1 = int(round(float(bbox_row["x1"])))
    y1 = int(round(float(bbox_row["y1"])))
    x2 = int(round(float(bbox_row["x2"])))
    y2 = int(round(float(bbox_row["y2"])))
    conf = float(bbox_row.get("confidence", 0.0))

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"Fighter {fighter_id}"
    track_id = bbox_row.get("track_id")
    if pd.notna(track_id):
        try:
            label += f" | track={int(track_id)}"
        except Exception:
            label += f" | track={track_id}"
    label += f" | conf={conf:.2f}"

    cv2.putText(
        frame,
        label,
        (x1, max(25, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def draw_debug_overlay(
    frame,
    frame_index: int,
    tracked_count: int,
    frames_with_pose: int,
    total_bbox_attempts: int,
    total_pose_successes: int,
    failed_pose_attempts: int,
    total_landmarks_saved: int,
    avg_landmarks_per_pose: float,
) -> None:
    lines = [
        f"Frame: {frame_index}",
        f"Lutadores no frame: {tracked_count}",
        f"Frames com pose: {frames_with_pose}",
        f"BBoxes tentadas: {total_bbox_attempts}",
        f"Poses ok: {total_pose_successes} | falhas: {failed_pose_attempts}",
        f"Landmarks salvos: {total_landmarks_saved}",
        f"Media landmarks/pose: {avg_landmarks_per_pose:.1f}",
    ]

    y = 35
    for text in lines:
        cv2.putText(
            frame,
            text,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65 if y > 35 else 0.8,
            (255, 255, 255) if y == 35 else (220, 220, 220),
            2,
            cv2.LINE_AA,
        )
        y += 28


def prepare_tracking_rows_for_frame(group: pd.DataFrame) -> list[dict]:
    """
    Mantém uma única bbox por fighter_id no frame,
    priorizando a de maior confiança.
    """
    if group.empty:
        return []

    group = group.copy()

    if "confidence" not in group.columns:
        group["confidence"] = 0.0

    group["fighter_id"] = group["fighter_id"].astype(int)

    group = (
        group.sort_values(
            by=["fighter_id", "confidence"],
            ascending=[True, False],
        )
        .drop_duplicates(subset=["fighter_id"], keep="first")
        .sort_values(by=["fighter_id"])
    )

    return group.to_dict("records")


def validate_tracking_dataframe(tracking_df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {
        "frame",
        "fighter_id",
        "track_id",
        "x1",
        "y1",
        "x2",
        "y2",
        "confidence",
        "class_id",
    }
    missing = required_columns - set(tracking_df.columns)
    if missing:
        raise ValueError(f"CSV de tracking sem colunas obrigatórias: {sorted(missing)}")

    tracking_df = tracking_df.copy()
    tracking_df["frame"] = pd.to_numeric(tracking_df["frame"], errors="raise").astype(int)
    tracking_df["fighter_id"] = pd.to_numeric(tracking_df["fighter_id"], errors="raise").astype(int)
    tracking_df["x1"] = pd.to_numeric(tracking_df["x1"], errors="raise").astype(float)
    tracking_df["y1"] = pd.to_numeric(tracking_df["y1"], errors="raise").astype(float)
    tracking_df["x2"] = pd.to_numeric(tracking_df["x2"], errors="raise").astype(float)
    tracking_df["y2"] = pd.to_numeric(tracking_df["y2"], errors="raise").astype(float)
    tracking_df["confidence"] = pd.to_numeric(tracking_df["confidence"], errors="coerce").fillna(0.0).astype(float)

    # remove bbox quebrada
    tracking_df = tracking_df[
        (tracking_df["x2"] > tracking_df["x1"]) &
        (tracking_df["y2"] > tracking_df["y1"])
    ].copy()

    tracking_df = tracking_df.sort_values(
        by=["frame", "fighter_id", "confidence"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    return tracking_df


def finalize_pose_dataframe(all_pose_rows: list[dict]) -> pd.DataFrame:
    columns = [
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

    pose_df = pd.DataFrame(all_pose_rows, columns=columns)

    if pose_df.empty:
        return pose_df

    pose_df = pose_df.copy()
    pose_df["frame"] = pd.to_numeric(pose_df["frame"], errors="raise").astype(int)
    pose_df["fighter_id"] = pd.to_numeric(pose_df["fighter_id"], errors="raise").astype(int)
    pose_df["landmark_id"] = pd.to_numeric(pose_df["landmark_id"], errors="raise").astype(int)
    pose_df["x"] = pd.to_numeric(pose_df["x"], errors="coerce").astype(float)
    pose_df["y"] = pd.to_numeric(pose_df["y"], errors="coerce").astype(float)
    pose_df["z"] = pd.to_numeric(pose_df["z"], errors="coerce").astype(float)
    pose_df["visibility"] = pd.to_numeric(pose_df["visibility"], errors="coerce").fillna(0.0).astype(float)

    pose_df = pose_df.sort_values(
        by=["frame", "fighter_id", "landmark_id", "visibility"],
        ascending=[True, True, True, False],
    )

    pose_df = pose_df.drop_duplicates(
        subset=["frame", "fighter_id", "landmark_id"],
        keep="first",
    ).reset_index(drop=True)

    return pose_df


def summarize_pose_dataframe(pose_df: pd.DataFrame) -> dict:
    if pose_df.empty:
        return {
            "rows": 0,
            "frames": 0,
            "fighters": 0,
            "mean_visibility": 0.0,
            "mean_landmarks_per_frame_fighter": 0.0,
        }

    grouped = (
        pose_df.groupby(["frame", "fighter_id"])
        .size()
        .reset_index(name="landmark_count")
    )

    return {
        "rows": int(len(pose_df)),
        "frames": int(pose_df["frame"].nunique()),
        "fighters": int(pose_df["fighter_id"].nunique()),
        "mean_visibility": float(pose_df["visibility"].mean()),
        "mean_landmarks_per_frame_fighter": float(grouped["landmark_count"].mean()),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Roda pose estimation com base no CSV de tracking."
    )
    parser.add_argument("--input", required=True, help="Caminho do vídeo de entrada")
    parser.add_argument(
        "--tracking-csv",
        default=None,
        help="Caminho do CSV de tracking. Se omitido, usa data/interim/tracked/{video}_tracks.csv",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Caminho do CSV de pose. Se omitido, usa data/interim/poses/{video}_pose.csv",
    )
    parser.add_argument(
        "--output-video",
        default=None,
        help="Caminho do vídeo anotado. Se omitido, usa data/outputs/annotated_videos/{video}_pose.mp4",
    )
    parser.add_argument("--model-complexity", type=int, default=1, help="0, 1 ou 2")
    parser.add_argument("--min-detection-conf", type=float, default=0.5)
    parser.add_argument("--min-tracking-conf", type=float, default=0.5)
    parser.add_argument(
        "--min-save-visibility",
        type=float,
        default=0.0,
        help=(
            "Se > 0, salva no CSV apenas landmarks com visibility >= esse valor. "
            "Use 0.0 para salvar todos."
        ),
    )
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

    default_tracking_csv, default_output_csv, default_output_video = build_default_paths(input_video)

    tracking_csv = Path(args.tracking_csv) if args.tracking_csv else default_tracking_csv
    output_csv = Path(args.output_csv) if args.output_csv else default_output_csv
    output_video = Path(args.output_video) if args.output_video else default_output_video

    if not tracking_csv.exists():
        raise FileNotFoundError(
            f"CSV de tracking não encontrado: {tracking_csv}\n"
            f"Rode primeiro o script de tracking."
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_video.parent.mkdir(parents=True, exist_ok=True)

    tracking_df = pd.read_csv(tracking_csv)
    tracking_df = validate_tracking_dataframe(tracking_df)

    tracking_by_frame: dict[int, list[dict]] = {}
    for frame_index, group in tracking_df.groupby("frame"):
        tracking_by_frame[int(frame_index)] = prepare_tracking_rows_for_frame(group)

    info = get_video_info(input_video)
    logger.info(f"Vídeo de entrada: {input_video}")
    logger.info(
        f"FPS={info['fps']:.2f} | RES={info['width']}x{info['height']} | "
        f"FRAMES={info['frame_count']}"
    )
    logger.info(f"Tracking CSV: {tracking_csv}")

    estimator = FighterPoseEstimator(
        model_complexity=args.model_complexity,
        min_detection_confidence=args.min_detection_conf,
        min_tracking_confidence=args.min_tracking_conf,
    )

    writer = None
    if not args.no_video:
        writer = SimpleVideoWriter(
            output_path=output_video,
            fps=info["fps"] if info["fps"] > 0 else 30,
            width=info["width"],
            height=info["height"],
        )

    all_pose_rows: list[dict] = []

    frames_with_tracking = 0
    frames_with_pose = 0
    total_bbox_attempts = 0
    total_pose_successes = 0
    failed_pose_attempts = 0
    total_landmarks_saved = 0
    total_landmarks_generated = 0
    frames_without_pose_despite_tracking = 0

    try:
        for frame_index, frame in tqdm(
            iter_video_frames(input_video),
            total=info["frame_count"],
            desc="Pose",
        ):
            tracked_rows = tracking_by_frame.get(frame_index, [])

            if tracked_rows:
                frames_with_tracking += 1

            frame_had_pose = False

            for bbox_row in tracked_rows:
                total_bbox_attempts += 1

                bbox_row_with_frame = dict(bbox_row)
                bbox_row_with_frame["frame"] = int(frame_index)

                try:
                    landmark_rows = estimator.estimate_from_bbox(frame, bbox_row_with_frame)
                except Exception as exc:
                    failed_pose_attempts += 1
                    logger.warning(
                        f"Falha ao estimar pose no frame={frame_index}, "
                        f"fighter_id={bbox_row_with_frame.get('fighter_id')}: {exc}"
                    )
                    landmark_rows = []

                if landmark_rows:
                    frame_had_pose = True
                    total_pose_successes += 1

                for row in landmark_rows:
                    row["frame"] = int(frame_index)

                total_landmarks_generated += len(landmark_rows)

                if writer is not None:
                    draw_bbox(frame, bbox_row_with_frame)
                    estimator.draw_landmarks_on_frame(
                        frame=frame,
                        landmark_rows=landmark_rows,
                        fighter_id=int(bbox_row_with_frame["fighter_id"]),
                    )

                save_rows = landmark_rows
                if args.min_save_visibility > 0:
                    save_rows = [
                        row
                        for row in landmark_rows
                        if float(row["visibility"]) >= args.min_save_visibility
                    ]

                total_landmarks_saved += len(save_rows)
                all_pose_rows.extend(save_rows)

            if frame_had_pose:
                frames_with_pose += 1
            elif tracked_rows:
                frames_without_pose_despite_tracking += 1

            if writer is not None:
                avg_landmarks_per_pose = (
                    total_landmarks_saved / total_pose_successes
                    if total_pose_successes > 0
                    else 0.0
                )

                draw_debug_overlay(
                    frame=frame,
                    frame_index=frame_index,
                    tracked_count=len(tracked_rows),
                    frames_with_pose=frames_with_pose,
                    total_bbox_attempts=total_bbox_attempts,
                    total_pose_successes=total_pose_successes,
                    failed_pose_attempts=failed_pose_attempts,
                    total_landmarks_saved=total_landmarks_saved,
                    avg_landmarks_per_pose=avg_landmarks_per_pose,
                )
                writer.write(frame)

    finally:
        estimator.close()
        if writer is not None:
            writer.release()

    pose_df = finalize_pose_dataframe(all_pose_rows)
    pose_df.to_csv(output_csv, index=False)

    pose_summary = summarize_pose_dataframe(pose_df)

    logger.info(f"CSV de pose salvo em: {output_csv}")
    if writer is not None:
        logger.info(f"Vídeo anotado salvo em: {output_video}")

    print("\nPose estimation concluída.")
    print(f"CSV: {output_csv}")
    if writer is not None:
        print(f"Vídeo: {output_video}")

    print(f"Total de linhas no CSV: {len(pose_df)}")
    print(f"Frames com tracking: {frames_with_tracking}")
    print(f"Frames com pose: {frames_with_pose}")
    print(f"Frames com tracking mas sem pose: {frames_without_pose_despite_tracking}")
    print(f"BBoxes tentadas: {total_bbox_attempts}")
    print(f"Poses bem-sucedidas: {total_pose_successes}")
    print(f"Falhas internas de pose: {failed_pose_attempts}")
    print(f"Landmarks gerados (antes do filtro): {total_landmarks_generated}")
    print(f"Landmarks salvos (após filtro): {total_landmarks_saved}")

    if total_bbox_attempts > 0:
        success_rate = (total_pose_successes / total_bbox_attempts) * 100.0
        print(f"Taxa de sucesso da pose por bbox: {success_rate:.2f}%")

    if info["frame_count"] > 0:
        frame_pose_coverage = (frames_with_pose / info["frame_count"]) * 100.0
        print(f"Cobertura de pose por frame: {frame_pose_coverage:.2f}%")

    print("\nResumo do CSV final:")
    print(f"Frames únicos no pose.csv: {pose_summary['frames']}")
    print(f"Lutadores únicos no pose.csv: {pose_summary['fighters']}")
    print(f"Mean visibility final: {pose_summary['mean_visibility']:.4f}")
    print(
        "Média de landmarks por frame/lutador: "
        f"{pose_summary['mean_landmarks_per_frame_fighter']:.2f}"
    )


if __name__ == "__main__":
    main()