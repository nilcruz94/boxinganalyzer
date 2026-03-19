from __future__ import annotations

from pathlib import Path


# ============================================================
# ROOT
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]


# ============================================================
# DATA ROOT
# ============================================================

DATA_DIR = ROOT_DIR / "data"


# ============================================================
# RAW
# ============================================================

RAW_DIR = DATA_DIR / "raw"
RAW_VIDEOS_DIR = RAW_DIR / "videos"
RAW_ANNOTATIONS_DIR = RAW_DIR / "annotations"


# ============================================================
# INTERIM
# ============================================================

INTERIM_DIR = DATA_DIR / "interim"
TRACKED_DIR = INTERIM_DIR / "tracked"
POSES_DIR = INTERIM_DIR / "poses"
FRAMES_DIR = INTERIM_DIR / "frames"

# Mantido porque sua estrutura já tem esse diretório
INTERIM_PROCESSED_DIR = INTERIM_DIR / "processed"
INTERIM_FEATURES_DIR = INTERIM_PROCESSED_DIR / "features"


# ============================================================
# PROCESSED
# ============================================================

PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_FEATURES_DIR = PROCESSED_DIR / "features"
DATASETS_DIR = PROCESSED_DIR / "datasets"
SEQUENCES_DIR = PROCESSED_DIR / "sequences"


# ============================================================
# LABELS
# ============================================================

LABELS_DIR = DATA_DIR / "labels"
REVIEWED_LABELS_DIR = LABELS_DIR / "reviewed"


# ============================================================
# OUTPUTS
# ============================================================

OUTPUTS_DIR = DATA_DIR / "outputs"
ANNOTATED_VIDEOS_DIR = OUTPUTS_DIR / "annotated_videos"
REPORTS_DIR = OUTPUTS_DIR / "reports"
CSV_DIR = OUTPUTS_DIR / "csv"
DEBUG_DIR = OUTPUTS_DIR / "debug"


# ============================================================
# HELPERS
# ============================================================

def ensure_project_dirs() -> None:
    dirs = [
        DATA_DIR,

        RAW_DIR,
        RAW_VIDEOS_DIR,
        RAW_ANNOTATIONS_DIR,

        INTERIM_DIR,
        TRACKED_DIR,
        POSES_DIR,
        FRAMES_DIR,
        INTERIM_PROCESSED_DIR,
        INTERIM_FEATURES_DIR,

        PROCESSED_DIR,
        PROCESSED_FEATURES_DIR,
        DATASETS_DIR,
        SEQUENCES_DIR,

        LABELS_DIR,
        REVIEWED_LABELS_DIR,

        OUTPUTS_DIR,
        ANNOTATED_VIDEOS_DIR,
        REPORTS_DIR,
        CSV_DIR,
        DEBUG_DIR,
    ]

    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)


def get_video_stem(video_path: str | Path) -> str:
    return Path(video_path).stem


def build_tracking_csv_path(video_path: str | Path) -> Path:
    return TRACKED_DIR / f"{get_video_stem(video_path)}_tracks.csv"


def build_pose_csv_path(video_path: str | Path) -> Path:
    return POSES_DIR / f"{get_video_stem(video_path)}_pose.csv"


def build_tracking_video_path(video_path: str | Path) -> Path:
    return ANNOTATED_VIDEOS_DIR / f"{get_video_stem(video_path)}_tracking.mp4"


def build_pose_video_path(video_path: str | Path) -> Path:
    return ANNOTATED_VIDEOS_DIR / f"{get_video_stem(video_path)}_pose.mp4"


def build_features_csv_path(video_path: str | Path) -> Path:
    return PROCESSED_FEATURES_DIR / f"{get_video_stem(video_path)}_features.csv"


def build_events_csv_path(video_path: str | Path) -> Path:
    return CSV_DIR / f"{get_video_stem(video_path)}_events.csv"


def build_event_frames_csv_path(video_path: str | Path) -> Path:
    return CSV_DIR / f"{get_video_stem(video_path)}_event_frames.csv"