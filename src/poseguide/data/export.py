"""Export pose joints to COCO and MediaPipe formats."""

from __future__ import annotations

from typing import Dict, List, Tuple

from poseguide.data.schema import JOINT_KEYS, Pose, MEDIAPIPE_LANDMARK_MAP

# COCO keypoint indices (17 keypoints)
COCO_KEYPOINTS = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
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
    "left_ankle",
    "right_ankle",
]

# Mapping from our joint key to COCO index (for the ones we have)
_JOINT_TO_COCO_INDEX = {
    "nose": 0,
    "l_shoulder": 5,
    "r_shoulder": 6,
    "l_elbow": 7,
    "r_elbow": 8,
    "l_wrist": 9,
    "r_wrist": 10,
    "l_hip": 11,
    "r_hip": 12,
    "l_knee": 13,
    "r_knee": 14,
    "l_ankle": 15,
    "r_ankle": 16,
}

# Mapping from COCO index to our joint key (for the ones we have)
_COCO_INDEX_TO_JOINT = {v: k for k, v in _JOINT_TO_COCO_INDEX.items()}


def _pose_to_keypoints_dict(pose: Pose) -> Dict[str, List[float]]:
    """Extract the joints dict from a Pose, ensuring all expected keys are present."""
    joints = pose.joints or {}
    # Ensure all JOINT_KEYS are present (should be, due to validation)
    return {key: joints.get(key, [0.0, 0.0, 0.0]) for key in JOINT_KEYS}


def pose_to_coco(pose: Pose) -> dict:
    """Convert a Pose to COCO keypoints format.

    Returns a dict with keys:
        - "keypoints": flat list of [x1, y1, v1, x2, y2, v2, ...] for 17 keypoints
        - "bbox": [x, y, width, height] (we compute a simple bounding box from the keypoints)
    """
    kpts_dict = _pose_to_keypoints_dict(pose)
    # Build COCO array in order
    coco_keypoints: List[float] = []
    for idx, name in enumerate(COCO_KEYPOINTS):
        if name in _JOINT_TO_COCO_INDEX.values():  # Actually we want to check if we have the joint for this COCO part
            # We have a mapping from COCO index to our joint key for the ones we have
            if idx in _COCO_INDEX_TO_JOINT:
                joint_key = _COCO_INDEX_TO_JOINT[idx]
                coords = kpts_dict[joint_key]
                # COCO expects [x, y, visibility] where visibility: 0=not labeled, 1=labeled but not visible, 2=labeled and visible
                # We set visibility to 2 (visible) for joints we have, 0 for missing (but we don't have missing in our map)
                coco_keypoints.extend([float(coords[0]), float(coords[1]), 2.0])
            else:
                # This COCO keypoint is not in our set (eye, ear) -> zero
                coco_keypoints.extend([0.0, 0.0, 0.0])
        else:
            # This COCO keypoint is not in our set (eye, ear) -> zero
            coco_keypoints.extend([0.0, 0.0, 0.0])

    # Compute bounding box from the keypoints we have (x,y coordinates)
    xs = [kpts_dict[k][0] for k in JOINT_KEYS if k in kpts_dict and kpts_dict[k][0] > 0]
    ys = [kpts_dict[k][1] for k in JOINT_KEYS if k in kpts_dict and kpts_dict[k][1] > 0]
    if xs and ys:
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        bbox = [min_x, min_y, max_x - min_x, max_y - min_y]
    else:
        bbox = [0.0, 0.0, 0.0, 0.0]

    return {"keypoints": coco_keypoints, "bbox": bbox}


def pose_to_mediapipe(pose: Pose) -> dict:
    """Convert a Pose to MediaPipe Pose landmarks format.

    Returns a dict with key "landmarks": list of 33 landmarks, each being [x, y, z, visibility].
    We set visibility to 2.0 for landmarks we have, 0.0 for those we don't.
    """
    kpts_dict = _pose_to_keypoints_dict(pose)
    # Build MediaPipe array of 33 landmarks
    landmarks: List[List[float]] = []
    for idx in range(33):
        if idx in MEDIAPIPE_LANDMARK_MAP:
            joint_key = MEDIAPIPE_LANDMARK_MAP[idx]
            coords = kpts_dict[joint_key]
            # MediaPipe visibility: 0=not present, 1=present but not visible, 2=present and visible
            # We set to 2.0 for landmarks we have.
            landmarks.append([float(coords[0]), float(coords[1]), float(coords[2]) if len(coords) > 2 else 0.0, 2.0])
        else:
            # Landmark we don't have
            landmarks.append([0.0, 0.0, 0.0, 0.0])

    return {"landmarks": landmarks}


def _coco_to_pose(coco_dict: dict) -> Pose:
    """Convert COCO keypoints dict to a Pose.

    Expects dict with "keypoints" list of length 17*3 = 51.
    We extract only the keypoints we have joints for.
    """
    kpts = coco_dict.get("keypoints", [])
    if len(kpts) != 51:
        raise ValueError("COCO keypoints list must have 51 values (17 points * 3)")

    # Build our joints dict from the COCO keypoints we care about
    joints: dict[str, list[float]] = {}
    for coco_index, our_key in _COCO_INDEX_TO_JOINT.items():
        x = kpts[coco_index * 3]
        y = kpts[coco_index * 3 + 1]
        # visibility = kpts[coco_index * 3 + 2]  # we ignore visibility for now
        joints[our_key] = [float(x), float(y), 0.0]  # we don't have z in COCO, set to 0

    # Build the Pose object (we'll need to provide id, name, etc. but for conversion we only need joints)
    # However, Pose requires id, name, etc. We'll set dummy values for the test; in practice, the caller should provide.
    # For round-trip test, we'll create a Pose with minimal fields.
    return Pose(
        id="converted",
        name="converted",
        standing=True,
        joints=joints,
    )


def _mediapipe_to_pose(mp_dict: dict) -> Pose:
    """Convert MediaPipe landmarks dict to a Pose.

    Expects dict with "landmarks" list of length 33, each [x, y, z, visibility].
    We extract only the landmarks we have joints for.
    """
    lms = mp_dict.get("landmarks", [])
    if len(lms) != 33:
        raise ValueError("MediaPipe landmarks list must have 33 points")

    joints: dict[str, list[float]] = {}
    for idx, joint_key in MEDIAPIPE_LANDMARK_MAP.items():
        lm = lms[idx]
        joints[joint_key] = [float(lm[0]), float(lm[1]), float(lm[2])]

    return Pose(
        id="converted",
        name="converted",
        standing=True,
        joints=joints,
    )