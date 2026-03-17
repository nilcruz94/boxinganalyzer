from pathlib import Path
import cv2


def get_video_info(video_path: str | Path) -> dict:
    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Vídeo não encontrado: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cap.release()

    return {
        "path": str(video_path),
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": frame_count,
    }


def iter_video_frames(video_path: str | Path):
    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Vídeo não encontrado: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {video_path}")

    frame_index = 0
    while True:
        success, frame = cap.read()
        if not success:
            break

        yield frame_index, frame
        frame_index += 1

    cap.release()