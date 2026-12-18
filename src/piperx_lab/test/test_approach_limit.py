import numpy as np
import pytest

from piperx_lab.grasp_candidate_filter import (
    REASON_APPROACH_FROM_BELOW, approach_from_above_or_horizontal,
    validate_candidates_payload,
)
from piperx_lab.graspnet_adapter import convert_grasps


@pytest.mark.parametrize(('direction', 'allowed'), [
    ([0, 0, -1], True), ([1, 0, 0], True), ([1, 0, -.1], True),
    ([0, 0, 1], False), ([1, 0, .1], False),
])
def test_direction_in_base_frame(direction, allowed):
    assert approach_from_above_or_horizontal(direction) == allowed


def test_payload_rejects_upward_movement_from_pregrasp():
    def candidate(ident, dz):
        tcp, pre = np.eye(4), np.eye(4)
        pre[:3, 3] = [-.04, 0, -dz]
        return {'id': ident, 'opening_m': .04, 'T_base_tcp': tcp.tolist(),
                'T_base_pregrasp_tcp': pre.tolist()}
    data = {'source': 'graspnet_sim_rgbd', 'frame': 'base_link',
            'candidates': [candidate(1, 0), candidate(2, .01), candidate(3, -.01)]}
    accepted, rejected = validate_candidates_payload(data, return_rejections=True)
    assert [c['id'] for c in accepted] == [1, 3]
    assert [(r['id'], r['reason']) for r in rejected] == [(2, REASON_APPROACH_FROM_BELOW)]


def test_graspnet_filter_uses_base_frame_not_camera_vertical():
    row = np.zeros(17)
    row[:4] = [.9, .04, .02, .02]
    row[4:13] = np.eye(3).reshape(-1)  # approach is camera +X
    # Rotate camera +X to base +Z: the grasp approaches from below.
    base_camera = np.eye(4)
    base_camera[:3, :3] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
    points = np.tile([.02, 0, 0], (6, 1))
    candidates, rejected = convert_grasps(row[None], base_camera, np.eye(4), np.eye(4), points)
    assert not candidates
    assert rejected[0]['reason'] == REASON_APPROACH_FROM_BELOW
