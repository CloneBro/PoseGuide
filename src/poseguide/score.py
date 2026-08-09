from __future__ import annotations

from pathlib import Path
from typing import Optional

from poseguide.data.loader import load_subject
from poseguide.models.catalog import get_pose_by_id
from poseguide.models.toy import ToyPoseRanker


def score_subject_against_pose(pose_id: str, subject_path: Path) -> dict:
    """Score a subject (JSON file) against a reference pose."""
    pose = get_pose_by_id(pose_id)
    if pose is None:
        raise KeyError(f"unknown pose {pose_id!r}")
    subject = load_subject(subject_path)
    result = ToyPoseRanker().score_match(pose, subject["joint_vector"])
    result["subject_id"] = subject.get("id")
    result["source"] = str(subject_path)
    return result


def score_subject_against_pose_mediapipe(pose_id: str, image_path: Path) -> dict:
    """Score an image (via MediaPipe) against a reference pose.
    Requires the 'vision' extra.
    """
    try:
        from poseguide.data.extract import extract_pose
    except ImportError as e:
        raise RuntimeError(
            "MediaPipe is not installed. Install the 'vision' extra to use this feature: "
            "pip install poseguide[vision]"
        ) from e
    # Extract subject from image using MediaPipe
    subject = extract_pose(image_path)  # uses default_mediapipe_detector internally
    pose = get_pose_by_id(pose_id)
    if pose is None:
        raise KeyError(f"unknown pose {pose_id!r}")
    result = ToyPoseRanker().score_match(pose, subject["joint_vector"])
    result["subject_id"] = subject.get("id")
    result["source"] = str(image_path)
    return result