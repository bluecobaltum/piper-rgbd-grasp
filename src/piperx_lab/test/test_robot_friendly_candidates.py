import numpy as np

from piperx_lab.robot_friendly_candidates import pose_variants


def test_variants_preserve_tip_position_and_tool_transform():
    tip = np.eye(4)
    tip[:3, 3] = [0.4, 0.02, 0.1]
    tool = np.eye(4)
    tool[:3, 3] = [0.01, 0.02, -0.14]
    original = {'id': 3, 'T_base_tip': tip.tolist(),
                'T_base_tcp': (tip @ tool).tolist(), 'approach_distance_m': .04,
                'rejection_reason': None, 'score': .8}
    variants = pose_variants([original])
    assert len(variants) == 8
    assert len({v['id'] for v in variants}) == 8
    for variant in variants:
        new_tip = np.array(variant['T_base_tip'])
        new_tcp = np.array(variant['T_base_tcp'])
        pre = np.array(variant['T_base_pregrasp_tcp'])
        assert np.allclose(new_tip[:3, 3], tip[:3, 3])
        assert np.allclose(np.linalg.inv(new_tip) @ new_tcp, tool)
        assert np.allclose(new_tip[:3, :3].T @ new_tip[:3, :3], np.eye(3))
        assert np.allclose(new_tcp[:3, 3] - pre[:3, 3], .04 * new_tip[:3, 2])
        assert variant['parent_candidate_id'] == 3
        assert variant['score'] is None
        assert variant['parent_graspnet_score'] == .8
        assert variant['contact_point_independently_validated'] is False


def test_rejected_original_has_no_variants():
    assert pose_variants([{'id': 4, 'rejection_reason': 'invalid'}]) == []
