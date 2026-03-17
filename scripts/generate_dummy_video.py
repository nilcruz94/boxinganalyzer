from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from src.core.paths import RAW_VIDEOS_DIR, ensure_project_dirs


def main():
    ensure_project_dirs()

    output_path = RAW_VIDEOS_DIR / "dummy_boxing.mp4"

    width, height = 1280, 720
    fps = 30
    duration_seconds = 8
    total_frames = fps * duration_seconds

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    if not writer.isOpened():
        raise RuntimeError(f"Não foi possível criar o vídeo: {output_path}")

    for i in range(total_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # Fundo
        frame[:] = (30, 30, 30)

        # "Ringue"
        cv2.rectangle(frame, (150, 120), (1130, 620), (80, 80, 80), 3)

        # Lutador 1
        x1 = 300 + int(i * 2)
        y1 = 350 + int(20 * np.sin(i / 8))
        cv2.circle(frame, (x1, y1 - 80), 30, (255, 0, 0), -1)  # cabeça
        cv2.rectangle(frame, (x1 - 25, y1 - 50), (x1 + 25, y1 + 50), (255, 0, 0), -1)  # corpo
        cv2.line(frame, (x1 - 20, y1 - 20), (x1 - 70, y1 - 40), (255, 0, 0), 8)  # braço
        cv2.line(frame, (x1 + 20, y1 - 20), (x1 + 60, y1 - 5), (255, 0, 0), 8)  # braço
        cv2.putText(
            frame,
            "Fighter A",
            (x1 - 45, y1 - 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2,
        )

        # Lutador 2
        x2 = 980 - int(i * 2)
        y2 = 350 + int(20 * np.cos(i / 8))
        cv2.circle(frame, (x2, y2 - 80), 30, (0, 0, 255), -1)
        cv2.rectangle(frame, (x2 - 25, y2 - 50), (x2 + 25, y2 + 50), (0, 0, 255), -1)
        cv2.line(frame, (x2 - 20, y2 - 20), (x2 - 60, y2 - 5), (0, 0, 255), 8)
        cv2.line(frame, (x2 + 20, y2 - 20), (x2 + 70, y2 - 40), (0, 0, 255), 8)
        cv2.putText(
            frame,
            "Fighter B",
            (x2 - 45, y2 - 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )

        cv2.putText(
            frame,
            f"Frame {i}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )

        writer.write(frame)

    writer.release()
    print(f"Vídeo dummy criado em: {output_path}")


if __name__ == "__main__":
    main()