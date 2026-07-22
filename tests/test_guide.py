def test_score_methods() -> None:
    """Test that the new method parameter works."""
    from pathlib import Path
    from poseguide.data.loader import list_sample_files
    from poseguide.guide.score import score_subject_toy, score_subject_against_pose

    samples = list_sample_files()
    assert samples
    # Use contrapposto sample
    path = next(p for p in samples if "contrapposto" in p.name)
    
    # Test toy method explicitly
    result_toy = score_subject_toy("contrapposto", path)
    assert "confidence" in result_toy
    assert result_toy["confidence"] >= 0.0  # toy model always works
    
    # Test auto method (should behave like toy for JSON files)
    result_auto = score_subject_against_pose("contrapposto", path)
    assert "confidence" in result_auto
    
    # They should be equivalent for JSON input
    assert result_toy["confidence"] == result_auto["confidence"]