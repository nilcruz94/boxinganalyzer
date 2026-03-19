from __future__ import annotations

from dataclasses import dataclass


# ============================================================
# MediaPipe Pose landmark ids
# ============================================================

LANDMARK_ID_TO_NAME: dict[int, str] = {
    0: "nose",
    1: "left_eye_inner",
    2: "left_eye",
    3: "left_eye_outer",
    4: "right_eye_inner",
    5: "right_eye",
    6: "right_eye_outer",
    7: "left_ear",
    8: "right_ear",
    9: "mouth_left",
    10: "mouth_right",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    17: "left_pinky",
    18: "right_pinky",
    19: "left_index",
    20: "right_index",
    21: "left_thumb",
    22: "right_thumb",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}

LANDMARK_NAME_TO_ID: dict[str, int] = {v: k for k, v in LANDMARK_ID_TO_NAME.items()}


# ============================================================
# Landmark groups
# ============================================================

FACE_LANDMARKS: list[str] = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
]

UPPER_BODY_LANDMARKS: list[str] = [
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
]

TORSO_LANDMARKS: list[str] = [
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
]

LOWER_BODY_LANDMARKS: list[str] = [
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]

LEFT_SIDE_LANDMARKS: list[str] = [
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "left_ear",
    "mouth_left",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "left_pinky",
    "left_index",
    "left_thumb",
    "left_hip",
    "left_knee",
    "left_ankle",
    "left_heel",
    "left_foot_index",
]

RIGHT_SIDE_LANDMARKS: list[str] = [
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "right_ear",
    "mouth_right",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "right_pinky",
    "right_index",
    "right_thumb",
    "right_hip",
    "right_knee",
    "right_ankle",
    "right_heel",
    "right_foot_index",
]

ALL_LANDMARKS: list[str] = [LANDMARK_ID_TO_NAME[i] for i in sorted(LANDMARK_ID_TO_NAME.keys())]


# ============================================================
# Boxing-priority landmarks
# ============================================================

BOXING_HEAD_LANDMARKS: list[str] = [
    "nose",
    "left_ear",
    "right_ear",
    "left_eye",
    "right_eye",
    "mouth_left",
    "mouth_right",
]

BOXING_ARM_LANDMARKS: list[str] = [
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
]

BOXING_CORE_LANDMARKS: list[str] = [
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
]

BOXING_LEG_LANDMARKS: list[str] = [
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

BOXING_PRIORITY_LANDMARKS: list[str] = [
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
]


# ============================================================
# Left-right pairs
# ============================================================

LEFT_RIGHT_PAIRS: list[tuple[str, str]] = [
    ("left_eye_inner", "right_eye_inner"),
    ("left_eye", "right_eye"),
    ("left_eye_outer", "right_eye_outer"),
    ("left_ear", "right_ear"),
    ("mouth_left", "mouth_right"),
    ("left_shoulder", "right_shoulder"),
    ("left_elbow", "right_elbow"),
    ("left_wrist", "right_wrist"),
    ("left_pinky", "right_pinky"),
    ("left_index", "right_index"),
    ("left_thumb", "right_thumb"),
    ("left_hip", "right_hip"),
    ("left_knee", "right_knee"),
    ("left_ankle", "right_ankle"),
    ("left_heel", "right_heel"),
    ("left_foot_index", "right_foot_index"),
]

LEFT_RIGHT_NAME_MAP: dict[str, str] = {}
for left_name, right_name in LEFT_RIGHT_PAIRS:
    LEFT_RIGHT_NAME_MAP[left_name] = right_name
    LEFT_RIGHT_NAME_MAP[right_name] = left_name


# ============================================================
# Common anchor points for features
# ============================================================

HEAD_REFERENCE_LANDMARKS: list[str] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
]

SHOULDER_REFERENCE_LANDMARKS: list[str] = [
    "left_shoulder",
    "right_shoulder",
]

HIP_REFERENCE_LANDMARKS: list[str] = [
    "left_hip",
    "right_hip",
]

WRIST_LANDMARKS: list[str] = [
    "left_wrist",
    "right_wrist",
]

ELBOW_LANDMARKS: list[str] = [
    "left_elbow",
    "right_elbow",
]

KNEE_LANDMARKS: list[str] = [
    "left_knee",
    "right_knee",
]


# ============================================================
# Dataclass helpers
# ============================================================

@dataclass(frozen=True)
class LandmarkTriplet:
    a: str
    b: str
    c: str


ELBOW_ANGLE_TRIPLETS: dict[str, LandmarkTriplet] = {
    "left": LandmarkTriplet("left_shoulder", "left_elbow", "left_wrist"),
    "right": LandmarkTriplet("right_shoulder", "right_elbow", "right_wrist"),
}

KNEE_ANGLE_TRIPLETS: dict[str, LandmarkTriplet] = {
    "left": LandmarkTriplet("left_hip", "left_knee", "left_ankle"),
    "right": LandmarkTriplet("right_hip", "right_knee", "right_ankle"),
}

TORSO_TILT_REFERENCE: tuple[str, str] = ("shoulder_center", "hip_center")


# ============================================================
# Utility functions
# ============================================================

def get_landmark_name(landmark_id: int) -> str:
    return LANDMARK_ID_TO_NAME[landmark_id]


def get_landmark_id(landmark_name: str) -> int:
    return LANDMARK_NAME_TO_ID[landmark_name]


def is_left_landmark(name: str) -> bool:
    return name.startswith("left_")


def is_right_landmark(name: str) -> bool:
    return name.startswith("right_")


def get_opposite_landmark_name(name: str) -> str | None:
    return LEFT_RIGHT_NAME_MAP.get(name)


def get_opposite_landmark_id(landmark_id: int) -> int | None:
    name = LANDMARK_ID_TO_NAME.get(landmark_id)
    if name is None:
        return None
    opposite_name = get_opposite_landmark_name(name)
    if opposite_name is None:
        return None
    return LANDMARK_NAME_TO_ID[opposite_name]


def landmark_names_to_ids(names: list[str]) -> list[int]:
    return [LANDMARK_NAME_TO_ID[name] for name in names]


def landmark_ids_to_names(ids: list[int]) -> list[str]:
    return [LANDMARK_ID_TO_NAME[i] for i in ids]


def is_boxing_priority_landmark(name: str) -> bool:
    return name in BOXING_PRIORITY_LANDMARKS


def get_boxing_priority_landmark_ids() -> list[int]:
    return landmark_names_to_ids(BOXING_PRIORITY_LANDMARKS)