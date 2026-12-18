from piperx_lab.lift_search import upward_offsets


def test_lift_candidates_rise_and_include_oblique_options():
    offsets = upward_offsets()
    assert (0., 0., .10) in offsets
    assert all(z > 0 for _, _, z in offsets)
    assert any(x or y for x, y, _ in offsets)
