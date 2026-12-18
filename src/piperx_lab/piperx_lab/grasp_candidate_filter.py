"""Shared GraspNet-to-Piper candidate filtering.

Candidate-level checks used by both candidate preparation and execution live
here so per-object callers cannot drift apart: Piper opening limits, jaw
target association, and a target-neighbourhood sanity check. MoveIt-stage
validation (IK, paths, staged contact) stays with the executor, which is
already object-agnostic.
"""
import math
from dataclasses import dataclass, asdict

import numpy as np

# Target widths, not measured contact forces; the simulated Piper opens 70 mm.
MAX_OPENING_M = 0.070
OPENING_MARGIN_M = 0.004
# GraspNet's idealized finger extends from x=depth-0.06 to x=depth.
GRASPNET_FINGER_LENGTH_M = 0.06
# P1-A: adaptive pregrasp distances. Short distances keep the no-contact
# gap requirement (the approach segment still starts outside the object).
APPROACH_DISTANCES_M = (0.10, 0.08, 0.06, 0.04, 0.02)
MAX_CANDIDATES = 40

# Structured rejection reasons emitted by validate_candidates_payload. These
# are data for reports, never silent drops.
REASON_OPENING_EXCEEDS_PROFILE = 'opening_exceeds_profile_limit'
REASON_REAL_OPENING_UNMEASURED = 'real_opening_limit_unmeasured'
REASON_INVALID_OPENING = 'invalid_opening_m'
REASON_APPROACH_FROM_BELOW = 'approach_from_below_horizontal'


def approach_from_above_or_horizontal(direction, tolerance=1e-6):
    """Direction is pregrasp-to-grasp in base_link, whose +Z points up."""
    direction = np.asarray(direction, dtype=float)
    if direction.shape != (3,) or not np.isfinite(direction).all():
        raise ValueError('approach direction must be a finite 3-vector')
    length = float(np.linalg.norm(direction))
    if length < 1e-9:
        raise ValueError('approach direction must be nonzero')
    return float(direction[2] / length) <= tolerance


@dataclass(frozen=True)
class OpeningLimitProfile:
    """An explicit, sourced gripper-opening limit (P0 opening contract).

    ``max_total_opening_m`` is the maximum *total* fingertip-to-fingertip
    opening (what ``opening_m`` means in candidates). A limit only exists
    together with its ``source``: an unsourced number is exactly how the
    URDF joint travel [0, 0.1] m got mistaken for a measured jaw opening.

    Profiles are serialisable (``to_dict``) and travel inside candidate
    payloads and reports so every acceptance/rejection can be traced back to
    the limit and its provenance.
    """
    name: str
    max_total_opening_m: float | None
    source: str
    measured_in_simulation: bool = False
    measured_on_real_robot: bool = False

    def to_dict(self):
        return asdict(self)

    @classmethod
    def simulation_gazebo_tested(cls):
        """The tested Gazebo runner opening. NOT a real-hardware claim."""
        return cls(
            name='simulation_gazebo_tested',
            max_total_opening_m=MAX_OPENING_M,
            source='当前 Gazebo runner 实测可用开口 OPEN_WIDTH_M=0.070 m（测试配置），'
                  '非实机硬件极限；URDF/驱动关节行程 [0, 0.1] m 不是实测开口依据',
            measured_in_simulation=True)

    @classmethod
    def real_piper_unmeasured(cls):
        """Real-robot profile before an on-site measurement exists.

        With no measured limit there is no basis to accept any candidate:
        everything is rejected with ``real_opening_limit_unmeasured`` instead
        of silently assuming the URDF travel or widening the sim limit.
        """
        return cls(
            name='real_piper_unmeasured',
            max_total_opening_m=None,
            source='实机 Piper 双指净开口未实测；在传入现场实测值与来源之前拒绝一切候选',
            measured_in_simulation=False,
            measured_on_real_robot=False)

    @classmethod
    def real_piper_measured(cls, max_total_opening_m, source):
        """Profile from an explicit field measurement; both parts required."""
        value = float(max_total_opening_m)
        if not math.isfinite(value) or not 0 < value <= 0.2:
            # 0.2 m is a unit-sanity bound (catches mm mistyped as m), not a
            # hardware claim.
            raise ValueError('measured opening must be a finite value in (0, 0.2] m')
        text = str(source or '').strip()
        if not text:
            raise ValueError('a measured opening profile requires a source string')
        return cls(name='real_piper_measured', max_total_opening_m=value,
                   source=text, measured_in_simulation=False,
                   measured_on_real_robot=True)


def points_in_jaw_volume(points, center, rotation, width, height, depth,
                         tolerance_m=0.0, finger_length_m=GRASPNET_FINGER_LENGTH_M):
    """Boolean mask of points inside the predicted jaw volume.

    GraspNet frame: +X approach, +Y opening, +Z transverse; the jaw runs from
    ``depth - finger_length_m`` to ``depth`` along local X. Deliberately a
    coarse target filter, not a contact proof.
    """
    points = np.asarray(points, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or rotation.shape != (3, 3):
        raise ValueError('jaw volume needs Nx3 points and a 3x3 rotation')
    local = (points - center) @ rotation
    return ((local[:, 0] >= depth - finger_length_m - tolerance_m) &
            (local[:, 0] <= depth + tolerance_m) &
            (np.abs(local[:, 1]) <= width / 2 + tolerance_m) &
            (np.abs(local[:, 2]) <= height / 2 + tolerance_m))


def validate_candidates_payload(data, *, max_opening_m=MAX_OPENING_M, profile=None,
                                return_rejections=False):
    """Validate a merged GraspNet candidate payload against an opening profile.

    Moved from the simulation runner so preparation and execution enforce the
    identical structure and opening rules.

    Opening semantics (changed from silent-drop): a candidate whose
    ``opening_m`` exceeds the profile limit is moved into the payload's
    ``rejected_candidates`` record with reason ``opening_exceeds_profile_limit``
    (profile name and limit included) instead of being silently discarded.
    With an unmeasured real-robot profile (``max_total_opening_m=None``) every
    candidate is rejected with ``real_opening_limit_unmeasured``; passing a
    measured value requires an explicit ``OpeningLimitProfile.real_piper_measured``.

    Returns the accepted candidates (backward compatible). With
    ``return_rejections=True`` returns ``(accepted, rejections)``. The payload
    dict gains ``opening_profile`` and ``rejected_candidates`` keys either way,
    so a serialised payload keeps the rejection evidence.

    Structural problems (wrong source/frame, missing list, more than
    ``MAX_CANDIDATES`` entries, malformed transforms, duplicate ids) still
    raise ValueError for the direct caller -- the executor contract is
    unchanged; upstream producers must bound their output instead. If every
    candidate is rejected on opening grounds the function returns an empty
    list plus the rejection records rather than raising.
    """
    if data.get('source') not in ('graspnet_sim_rgbd', 'graspnet_fusion') or data.get('frame') != 'base_link':
        raise ValueError('Expected simulated RGB-D GraspNet candidates in base_link')
    candidates = data.get('candidates')
    if not isinstance(candidates, list):
        raise ValueError('Candidate payload lacks a candidates list')
    if not candidates:
        # Structured reason: every candidate was already rejected upstream
        # (revalidation/rotation), so the executor can attribute the failure
        # precisely instead of a generic count error.
        raise ValueError('empty_candidate_payload: no candidate survived upstream revalidation')
    if len(candidates) > MAX_CANDIDATES:
        raise ValueError(f'Expected 1 to {MAX_CANDIDATES} GraspNet candidates')
    if profile is None:
        if max_opening_m == MAX_OPENING_M:
            profile = OpeningLimitProfile.simulation_gazebo_tested()
        else:
            profile = OpeningLimitProfile(
                name='custom_max_opening_m', max_total_opening_m=float(max_opening_m),
                source='caller-supplied max_opening_m; no named profile')
    valid, rejections, seen_ids = [], [], set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError('Each GraspNet candidate must be an object')
        ident = candidate.get('id')
        if not isinstance(ident, int) or isinstance(ident, bool) or ident in seen_ids:
            raise ValueError('Candidate IDs must be unique integers')
        seen_ids.add(ident)
        width = float(candidate.get('opening_m', float('nan')))

        def reject(reason, opening=width):
            rejections.append({'id': ident, 'reason': reason,
                               'opening_m': opening if math.isfinite(opening) else None,
                               'profile': profile.name,
                               'profile_source': profile.source,
                               'max_total_opening_m': profile.max_total_opening_m})

        if not math.isfinite(width) or width <= 0:
            reject(REASON_INVALID_OPENING)
            continue
        if profile.max_total_opening_m is None:
            reject(REASON_REAL_OPENING_UNMEASURED)
            continue
        if width > profile.max_total_opening_m:
            reject(REASON_OPENING_EXCEEDS_PROFILE)
            continue
        matrices = []
        for key in ('T_base_tcp', 'T_base_pregrasp_tcp'):
            matrix = np.asarray(candidate.get(key), dtype=float)
            if (matrix.shape != (4, 4) or not np.all(np.isfinite(matrix))
                    or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
                    or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4)
                    or not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-4)):
                raise ValueError(f'Candidate {ident}: invalid {key}')
            matrices.append(matrix)
        distance = np.linalg.norm(matrices[0][:3, 3] - matrices[1][:3, 3])
        if (not 0.01 <= distance <= 0.2
                or not np.allclose(matrices[0][:3, :3], matrices[1][:3, :3], atol=1e-4)):
            raise ValueError(f'Candidate {ident}: invalid pregrasp offset or orientation')
        if not approach_from_above_or_horizontal(matrices[0][:3, 3] - matrices[1][:3, 3]):
            reject(REASON_APPROACH_FROM_BELOW)
            continue
        valid.append(candidate)
    # The rejection record stays attached to the payload so downstream
    # serialisation and reports keep the evidence; nothing is silently gone.
    data['opening_profile'] = profile.to_dict()
    data['rejected_candidates'] = rejections
    if return_rejections:
        return valid, rejections
    return valid


def neighborhood_radius_m(dimensions_m, margin_m=0.04):
    """Target-neighbourhood radius from observed dimensions: half diagonal + margin."""
    dimensions = np.asarray(dimensions_m, dtype=float)
    if dimensions.shape != (3,) or not np.all(np.isfinite(dimensions)) or np.any(dimensions <= 0):
        raise ValueError('neighborhood radius needs positive observed dimensions')
    return float(0.5 * np.linalg.norm(dimensions) + margin_m)


def candidate_center_near_target(candidate, target_center_base, radius_m):
    """Whether the predicted grip centre sits in a reasonable target neighbourhood.

    The grip centre is the fingertip midpoint (``T_base_tip``); the flange
    ``T_base_tcp`` trails it by the model tip offset and is not near the
    object by design. A coarse sanity filter on top of jaw association; it
    does not validate contact geometry.
    """
    frame = candidate.get('T_base_tip', candidate.get('T_base_tcp'))
    pose = np.asarray(frame, dtype=float)
    if pose.shape != (4, 4):
        raise ValueError('candidate lacks a valid T_base_tip or T_base_tcp')
    center = np.asarray(target_center_base, dtype=float)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError('target center must be 3 finite numbers')
    return float(np.linalg.norm(pose[:3, 3] - center)) <= float(radius_m)
