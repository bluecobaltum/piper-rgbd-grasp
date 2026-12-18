"""Gripper opening contract tests (no ROS).

Covers the axis contract GraspNet->Piper tip frame, the jaw-volume predicate
against the GraspNet collision-model geometry, the opening unit chain down to
gripper joint commands, and the explicit OpeningLimitProfile semantics of
``validate_candidates_payload`` (rejections are data, never silent drops).

Geometry reference: third_party/graspnet-baseline/utils/collision_detector.py
-- finger_length=0.06, finger_width=0.01, fingers along local +X from
depth-0.06 to depth, target volume |y| <= width/2 between the pads.
"""
import math

import numpy as np
import pytest

from piperx_lab.grasp_candidate_filter import (
    GRASPNET_FINGER_LENGTH_M,
    MAX_CANDIDATES,
    MAX_OPENING_M,
    OPENING_MARGIN_M,
    OpeningLimitProfile,
    points_in_jaw_volume,
    validate_candidates_payload,
)
from piperx_lab.gripper_mapping import (
    gripper_joint_positions_m,
    joint_feedback_to_total_open_m,
    network_opening_m,
    per_finger_travel_m,
    to_mm,
)


def _graspnet_rotation(approach, opening):
    """Right-handed rotation whose columns are (approach, opening, X x Y)."""
    approach = np.asarray(approach, float)
    approach = approach / np.linalg.norm(approach)
    opening = np.asarray(opening, float)
    opening = opening / np.linalg.norm(opening)
    transverse = np.cross(approach, opening)  # GraspNet +Z = X x Y
    rotation = np.column_stack((approach, opening, transverse))
    assert np.isclose(np.linalg.det(rotation), 1.0)
    return rotation


def _prediction_row(score, width, height, depth, rotation, center):
    row = np.zeros(17)
    row[0], row[1], row[2], row[3] = score, width, height, depth
    row[4:13] = np.asarray(rotation, float).reshape(-1)
    row[13:16] = center
    return row


def _target_points_near_tip(center, rotation, depth, count=8):
    """Surface points on the pads: at the tip, spread along opening/transverse."""
    tip = np.asarray(center, float) + rotation[:, 0] * depth
    offsets = []
    for y in (-0.005, 0.0, 0.005):
        for z in (-0.003, 0.003):
            offsets.append(rotation[:, 1] * y + rotation[:, 2] * z)
    return np.asarray([tip + offset for offset in offsets[:count]])


def _convert_one(rotation, center=(0.4, 0.0, 0.1), width=0.04, depth=0.02):
    """Run convert_grasps for a single known GraspNet pose (camera == base)."""
    from piperx_lab.graspnet_adapter import convert_grasps

    rotation = np.asarray(rotation, float)
    row = _prediction_row(0.9, width, 0.02, depth, rotation, center)
    target = _target_points_near_tip(center, rotation, depth)
    candidates, rejected = convert_grasps(row[None, :], np.eye(4), np.eye(4),
                                          np.eye(4), target)
    assert not rejected, rejected
    return candidates


def test_graspnet_to_piper_axis_mapping():
    # Identity GraspNet pose: approach = camera +X, opening = camera +Y.
    rotation = np.eye(3)
    candidates = _convert_one(rotation)
    assert len(candidates) == 5  # one per APPROACH_DISTANCES_M entry
    for candidate in candidates:
        tip = np.asarray(candidate['T_base_tip'])
        np.testing.assert_allclose(tip[:3, 2], [1, 0, 0], atol=1e-9)   # approach
        np.testing.assert_allclose(tip[:3, 1], [0, 1, 0], atol=1e-9)   # opening
        np.testing.assert_allclose(tip[:3, 0], [0, 0, -1], atol=1e-9)  # transverse
        np.testing.assert_allclose(candidate['approach_direction'], [1, 0, 0], atol=1e-9)
        np.testing.assert_allclose(tip[:3, 3], [0.42, 0, 0.1], atol=1e-9)  # center+depth

    # Approach towards camera -Z, opening along camera +X.
    rotation = _graspnet_rotation(approach=[0, 0, -1], opening=[1, 0, 0])
    candidates = _convert_one(rotation)
    for candidate in candidates:
        tip = np.asarray(candidate['T_base_tip'])
        np.testing.assert_allclose(tip[:3, 2], [0, 0, -1], atol=1e-9)   # approach
        np.testing.assert_allclose(tip[:3, 1], [1, 0, 0], atol=1e-9)    # opening
        np.testing.assert_allclose(candidate['approach_direction'], [0, 0, -1], atol=1e-9)
        # Transverse is GraspNet +Z mapped through the adapter alignment.
        np.testing.assert_allclose(tip[:3, 0], [0, 1, 0], atol=1e-9)
        # Pregrasp trails the TCP along the approach by approach_distance_m.
        pregrasp = np.asarray(candidate['T_base_pregrasp_tcp'])
        offset = np.linalg.norm(pregrasp[:3, 3] - np.asarray(candidate['T_base_tcp'])[:3, 3])
        assert offset == pytest.approx(candidate['approach_distance_m'])


def test_points_in_jaw_volume_matches_graspnet_geometry():
    assert GRASPNET_FINGER_LENGTH_M == 0.06  # collision_detector.py finger_length
    center = np.array([0.5, 0.0, 0.1])
    rotation = np.eye(3)
    width, height, depth = 0.04, 0.02, 0.01

    # Pad-region points: x within [depth-0.06, depth], |y| <= width/2.
    # (Boundaries themselves sit one ulp outside after the centre offset, so
    # interior representatives are used; exact bounds are covered by the
    # tolerance case below.)
    inside = np.array([
        [depth - 0.06, 0.0, 0.0],           # finger root (x = depth-0.06)
        [depth - 0.03, width / 2, 0.0],     # on the pad plane
        [depth - 1e-4, -width / 2, 0.9 * height / 2],
        [depth - 0.02, 0.0, -0.9 * height / 2],
    ])
    assert points_in_jaw_volume(center + inside, center, rotation,
                                width, height, depth).all()

    outside = np.array([
        [depth + 0.001, 0.0, 0.0],              # in front of the fingers
        [depth - 0.061, 0.0, 0.0],              # behind the fingers
        [depth - 0.03, width / 2 + 0.001, 0.0],  # inside the finger body, not between pads
        [depth - 0.03, -(width / 2 + 0.01), 0.0],  # beyond the far finger
        [depth - 0.03, 0.0, height / 2 + 0.001],   # beyond the height window
    ])
    assert not points_in_jaw_volume(center + outside, center, rotation,
                                    width, height, depth).any()

    # A tolerance widens every bound symmetrically.
    assert points_in_jaw_volume(center + np.array([[depth + 0.001, 0, 0]]),
                                center, rotation, width, height, depth,
                                tolerance_m=0.005).all()


def test_opening_unit_chain_to_joint_command():
    predicted_width = 0.042
    total = network_opening_m(predicted_width)
    assert total == pytest.approx(predicted_width + OPENING_MARGIN_M)  # 0.046
    per_finger = per_finger_travel_m(total)
    assert per_finger == pytest.approx(total / 2)
    joints = gripper_joint_positions_m(total)
    assert joints == pytest.approx([total, total / 2, -total / 2])
    # run_grasp.command_gripper sends [opening, opening/2, -opening/2]; the
    # mirrored finger feedback must reconstruct the same total opening.
    assert joint_feedback_to_total_open_m(joints[1], joints[2]) == pytest.approx(total)
    assert to_mm(total) == 46.0
    with pytest.raises(ValueError):
        per_finger_travel_m(MAX_OPENING_M + 0.001)  # beyond the mapped jaw range


def _candidate(ident, opening_m, score=0.9):
    tcp = np.eye(4)
    pregrasp = np.eye(4)
    pregrasp[0, 3] = 0.06  # 60 mm pregrasp offset along +x, same orientation
    return {'id': ident, 'opening_m': opening_m, 'score': score,
            'T_base_tcp': tcp.tolist(), 'T_base_pregrasp_tcp': pregrasp.tolist()}


def _payload(*candidates):
    return {'source': 'graspnet_sim_rgbd', 'frame': 'base_link',
            'candidates': list(candidates)}


def test_opening_profile_simulation_gazebo_tested():
    profile = OpeningLimitProfile.simulation_gazebo_tested()
    assert profile.max_total_opening_m == pytest.approx(0.070)
    assert profile.measured_in_simulation is True
    assert profile.measured_on_real_robot is False
    assert profile.source  # a limit without a source string is not a limit

    payload = _payload(_candidate(0, 0.066), _candidate(1, 0.075), _candidate(2, 0.050))
    valid, rejections = validate_candidates_payload(payload, profile=profile,
                                                    return_rejections=True)
    assert [c['id'] for c in valid] == [0, 2]
    assert len(rejections) == 1
    record = rejections[0]
    assert record['id'] == 1
    assert record['reason'] == 'opening_exceeds_profile_limit'
    assert record['profile'] == profile.name
    assert record['max_total_opening_m'] == pytest.approx(0.070)
    assert record['opening_m'] == pytest.approx(0.075)
    # The record travels with the payload for downstream reports.
    assert payload['rejected_candidates'] == rejections
    assert payload['opening_profile']['name'] == profile.name
    assert payload['opening_profile']['source'] == profile.source


def test_opening_profile_real_unmeasured_rejects_everything():
    profile = OpeningLimitProfile.real_piper_unmeasured()
    assert profile.max_total_opening_m is None
    payload = _payload(_candidate(0, 0.066), _candidate(1, 0.075))
    valid, rejections = validate_candidates_payload(payload, profile=profile,
                                                    return_rejections=True)
    assert valid == []  # no exception: an empty result with reasons is the contract
    assert {r['id'] for r in rejections} == {0, 1}
    assert all(r['reason'] == 'real_opening_limit_unmeasured' for r in rejections)
    assert all(r['profile'] == 'real_piper_unmeasured' for r in rejections)


def test_opening_profile_real_measured_filters_by_value():
    profile = OpeningLimitProfile.real_piper_measured(
        0.082, 'field caliper 3-point jaw measurement 2026-11-11')
    assert profile.measured_on_real_robot is True
    payload = _payload(_candidate(0, 0.079), _candidate(1, 0.087))
    valid, rejections = validate_candidates_payload(payload, profile=profile,
                                                    return_rejections=True)
    assert [c['id'] for c in valid] == [0]
    assert rejections[0]['reason'] == 'opening_exceeds_profile_limit'
    assert rejections[0]['profile_source'] == profile.source
    # Both a value and a source are mandatory for a measured profile.
    with pytest.raises(ValueError):
        OpeningLimitProfile.real_piper_measured(0.082, '')
    with pytest.raises(ValueError):
        OpeningLimitProfile.real_piper_measured(float('nan'), 'x')
    with pytest.raises(ValueError):
        OpeningLimitProfile.real_piper_measured(82.0, 'mm value mistyped as m')


def test_validate_candidates_payload_backward_compatible_default():
    payload = _payload(_candidate(0, 0.05), _candidate(1, 0.09))
    valid = validate_candidates_payload(payload)  # plain list, as before
    assert [c['id'] for c in valid] == [0]
    # ... but the wide candidate is now recorded, not silently dropped.
    assert [r['id'] for r in payload['rejected_candidates']] == [1]
    assert payload['rejected_candidates'][0]['reason'] == 'opening_exceeds_profile_limit'

    # Legacy keyword still works on its own (0.05 > 0.048 -> all rejected,
    # returned as an empty list instead of a ValueError).
    small = _payload(_candidate(0, 0.05))
    valid = validate_candidates_payload(small, max_opening_m=0.048)
    assert valid == []
    assert small['rejected_candidates'][0]['reason'] == 'opening_exceeds_profile_limit'
    assert small['opening_profile']['name'] == 'custom_max_opening_m'


def test_validate_candidates_payload_all_rejected_returns_empty():
    payload = _payload(_candidate(0, 0.09), _candidate(1, 0.095))
    valid, rejections = validate_candidates_payload(payload, return_rejections=True)
    assert valid == []
    assert len(rejections) == 2
    assert set(rejections[0]) >= {'id', 'reason', 'profile', 'profile_source',
                                  'max_total_opening_m', 'opening_m'}


def test_validate_candidates_payload_structural_contract_unchanged():
    with pytest.raises(ValueError, match='Expected simulated RGB-D'):
        validate_candidates_payload({'source': 'other', 'frame': 'base_link',
                                     'candidates': [_candidate(0, 0.05)]})
    with pytest.raises(ValueError, match='empty_candidate_payload'):
        validate_candidates_payload(_payload())
    with pytest.raises(ValueError, match='1 to 40'):
        validate_candidates_payload(_payload(*[_candidate(i, 0.05)
                                               for i in range(MAX_CANDIDATES + 1)]))
    with pytest.raises(ValueError, match='unique'):
        validate_candidates_payload(_payload(_candidate(0, 0.05), _candidate(0, 0.05)))
    with pytest.raises(ValueError, match='invalid T_base_pregrasp_tcp'):
        broken = _candidate(0, 0.05)
        broken['T_base_pregrasp_tcp'] = np.eye(4)[:3].tolist()
        validate_candidates_payload(_payload(broken))
    # Non-finite opening is a data defect recorded as a rejection, not an
    # exception and not a silent drop.
    payload = _payload({'id': 0, 'opening_m': float('nan'),
                        'T_base_tcp': np.eye(4).tolist(),
                        'T_base_pregrasp_tcp': np.eye(4).tolist()})
    valid, rejections = validate_candidates_payload(payload, return_rejections=True)
    assert valid == []
    assert rejections[0]['reason'] == 'invalid_opening_m'


def test_validate_candidates_payload_rejects_missing_and_bad_ids():
    payload = _payload({'opening_m': 0.05, 'T_base_tcp': np.eye(4).tolist(),
                        'T_base_pregrasp_tcp': np.eye(4).tolist()})
    with pytest.raises(ValueError, match='unique'):
        validate_candidates_payload(payload)
    with pytest.raises(ValueError, match='unique'):
        validate_candidates_payload(_payload(_candidate(True, 0.05)))
