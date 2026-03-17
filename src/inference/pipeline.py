from pathlib import Path
import cv2

from src.core.logger import get_logger
from src.io.video_reader import get_video_info, iter_video_frames
from src.io.video_writer import SimpleVideoWriter

logger = get_logger("pipeline")


def process_video(input_path: str | Path, output_path: str | Path) -> dict:
    info = get_video_info(input_path)

    logger.info(f"Lendo vídeo: {input_path}")
    logger.info(
        f"FPS={info['fps']:.2f} | RES={info['width']}x{info['height']} | "
        f"FRAMES={info['frame_count']}"
    )

    writer = SimpleVideoWriter(
        output_path=output_path,
        fps=info["fps"] if info["fps"] > 0 else 30,
        width=info["width"],
        height=info["height"],
    )

    processed_frames = 0

    for frame_index, frame in iter_video_frames(input_path):
        cv2.putText(
            frame,
            "PIPELINE OK",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 0),
            3,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"Frame: {frame_index}",
            (30, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        writer.write(frame)
        processed_frames += 1

    writer.release()

    result = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "processed_frames": processed_frames,
        "fps": info["fps"],
        "width": info["width"],
        "height": info["height"],
    }

    logger.info(f"Vídeo processado com sucesso: {output_path}")
    return result