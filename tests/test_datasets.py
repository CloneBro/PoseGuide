from __future__ import annotations

from poseguide.data.datasets import (
    load_dataset_index,
    get_dataset_count,
    get_dataset_names,
)


def test_load_dataset_index() -> None:
    data = load_dataset_index()
    # We expect at least the 8 datasets we added
    assert len(data) >= 8
    # Check that each entry has the expected keys
    for entry in data:
        assert "Dataset" in entry
        assert "Description" in entry
        assert "License" in entry
        assert "Download Link" in entry


def test_get_dataset_count() -> None:
    count = get_dataset_count()
    assert count >= 8


def test_get_dataset_names() -> None:
    names = get_dataset_names()
    assert len(names) >= 8
    # Check that a few known datasets are present
    expected = {"COCO Keypoints 2017", "MPII Human Pose", "Human3.6M", "Leeds Sports Pose (LSP)"}
    for e in expected:
        assert e in names
