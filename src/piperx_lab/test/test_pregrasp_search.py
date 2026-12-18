import numpy as np
from piperx_lab.pregrasp_search import spatial_pregrasps
from piperx_lab.grasp_candidate_filter import validate_candidates_payload


def test_spatial_hypotheses_preserve_final_grasp_and_are_bounded():
    goal = np.eye(4)
    goal[:3, 3] = [.4, 0, .1]
    pre = goal.copy()
    pre[2, 3] += .04
    c = {'id': 10, 'model_id': 2, 'score': .75, 'opening_m': .04,
         'T_base_tcp': goal.tolist(), 'T_base_tip': goal.tolist(),
         'T_base_pregrasp_tcp': pre.tolist()}
    result = spatial_pregrasps([c], limit=5)
    assert len(result) == 5
    assert len({x['id'] for x in result}) == 5
    for x in result:
        np.testing.assert_allclose(x['T_base_tcp'], goal)
        np.testing.assert_allclose(x['T_base_tip'], goal)
        assert x['score'] == .75
        assert np.asarray(x['T_base_pregrasp_tcp'])[2, 3] >= goal[2, 3]
    payload = {'source': 'graspnet_sim_rgbd', 'frame': 'base_link', 'candidates': result}
    accepted, rejected = validate_candidates_payload(payload, return_rejections=True)
    assert len(accepted) == 5
    assert not rejected
