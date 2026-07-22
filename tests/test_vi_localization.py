def test_language_fallback():
    """Test that pose loading falls back to English when translation missing."""
    from poseguide.data.loader import set_language, load_pose
    from pathlib import Path
    
    # Set language to Vietnamese
    set_language("vi")
    
    # Load a pose that should have translation (arms_crossed)
    pose_path = Path(__file__).parent.parent / "data" / "poses" / "arms_crossed.json"
    pose = load_pose(pose_path)
    
    # Should have Vietnamese name and tips
    assert pose["name"] == "Hai Tay Đứng Chéo"
    assert "Giữ vai thư giãn" in pose["tips"][0]
    assert "Cằm hơi xuống để có đường nét hàm mạnh mẽ" in pose["tips"][1]
    
    # Reset to None (should fall back to English)
    set_language(None)
    pose = load_pose(pose_path)
    
    # Should have English name and tips
    assert pose["name"] == "Arms Crossed"
    assert "Keep shoulders relaxed" in pose["tips"][0]
    assert "Chin slightly down" in pose["tips"][1]


def test_language_vi_specific():
    """Test Vietnamese translation works correctly."""
    from poseguide.data.loader import set_language, load_pose
    from pathlib import Path
    
    set_language("vi")
    
    # Test a few poses
    test_cases = [
        ("arms_crossed.json", "Hai Tay Đứng Chéo", ["Giữ vai thư giãn", "Cằm hơi xuống để có đường nét hàm mạnh mẽ"]),
        ("arms_raised.json", "Hai Tay Nâng Lên", ["Giữ vai xuống và sau lưng thẳng", "Nhìn ngang hoặc hơi lên trên"]),
    ]
    
    for filename, expected_name, expected_tips in test_cases:
        pose_path = Path(__file__).parent.parent / "data" / "poses" / filename
        pose = load_pose(pose_path)
        assert pose["name"] == expected_name
        assert pose["tips"][0] == expected_tips[0]
        assert pose["tips"][1] == expected_tips[1]
    
    # Reset
    set_language(None)


if __name__ == "__main__":
    test_language_fallback()
    test_language_vi_specific()
    print("All tests passed!")