from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"
RAW_VIDEOS_DIR = DATA_DIR / "raw" / "videos"
RAW_ANNOTATIONS_DIR = DATA_DIR / "raw" / "annotations"

INTERIM_DIR = DATA_DIR / "interim"
TRACKED_DIR = INTERIM_DIR / "tracked"
POSES_DIR = INTERIM_DIR / "poses"
FRAMES_DIR = INTERIM_DIR / "frames"

PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = DATA_DIR / "outputs"
ANNOTATED_VIDEOS_DIR = OUTPUTS_DIR / "annotated_videos"
REPORTS_DIR = OUTPUTS_DIR / "reports"
CSV_DIR = OUTPUTS_DIR / "csv"
DEBUG_DIR = OUTPUTS_DIR / "debug"


def ensure_project_dirs() -> None:
    dirs = [
        RAW_VIDEOS_DIR,
        RAW_ANNOTATIONS_DIR,
        TRACKED_DIR,
        POSES_DIR,
        FRAMES_DIR,
        PROCESSED_DIR,
        ANNOTATED_VIDEOS_DIR,
        REPORTS_DIR,
        CSV_DIR,
        DEBUG_DIR,
    ]
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)