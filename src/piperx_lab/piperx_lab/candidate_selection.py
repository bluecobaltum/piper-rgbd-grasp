"""Bounded grasp-candidate selection: ranking, dedup, pose diversity.

Pure python/numpy, zero ROS. Upstream producers (candidate preparation, ROI
merging, symmetry augmentation) call :func:`select_candidates` so the
executor's 1-to-40 payload contract is guaranteed by construction instead of
by an exception deep in the pipeline.

Selection is deterministic and every dropped candidate keeps a
machine-readable reason in the report; nothing is silently discarded.

1. Ranking: ``(-confidence, -score, approach_distance_m)``; missing fields
   count as 0. Confidence is the documented ordering heuristic from
   ``grasp_candidates.revalidate_candidate`` -- a ranking prior, never a
   success probability.
2. Near-duplicate removal compares tip position, full tip orientation,
   approach direction, pregrasp distance and opening. Unknown values are
   retained rather than merged. Distinct standoffs and wrist rolls matter
   for IK and collision checks.
3. Pose diversity: candidates are bucketed by approach azimuth (8 sectors)
   x tilt (4 bands) x model_id and filled round-robin so a single posture
   bucket cannot monopolise the budget; overflow is dropped with reason
   ``budget_diversity``.
"""
import math

import numpy as np

from piperx_lab.grasp_candidate_filter import MAX_CANDIDATES

#: Tip translations closer than this (and directions closer than the angle
#: below) are the same physical grasp for selection purposes.
DUPLICATE_TRANSLATION_M = 0.001
DUPLICATE_ANGLE_RAD = math.radians(3.0)
AZIMUTH_BUCKETS = 8
TILT_BUCKETS = 4

REASON_DUPLICATE_POSE = 'duplicate_pose'
REASON_BUDGET_DIVERSITY = 'budget_diversity'


def _as_float(value):
    """Ranking value with the documented missing-field-as-0 rule."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _rank_key(candidate):
    """Sort key: best confidence, then best score, then shortest approach."""
    return (-_as_float(candidate.get('confidence')),
            -_as_float(candidate.get('score')),
            _as_float(candidate.get('approach_distance_m')))


def _tip_position(candidate):
    """Fingertip-midpoint position from T_base_tip (fallback T_base_tcp)."""
    for key in ('T_base_tip', 'T_base_tcp'):
        frame = candidate.get(key)
        if frame is None:
            continue
        matrix = np.asarray(frame, dtype=float)
        if matrix.shape == (4, 4) and np.isfinite(matrix).all():
            return matrix[:3, 3]
    return None


def _approach_direction(candidate):
    """Unit approach vector: explicit field, else tip-frame +Z column."""
    vector = candidate.get('approach_direction')
    if vector is not None:
        array = np.asarray(vector, dtype=float)
        if array.shape == (3,) and np.isfinite(array).all():
            norm = float(np.linalg.norm(array))
            if norm > 1e-9:
                return array / norm
    for key in ('T_base_tip', 'T_base_tcp'):
        frame = candidate.get(key)
        if frame is None:
            continue
        matrix = np.asarray(frame, dtype=float)
        if matrix.shape == (4, 4) and np.isfinite(matrix).all():
            return matrix[:3, 2]
    return None


def _duplicate_contract_matches(a, b):
    """Conservatively merge only equivalent wrist pose and approach settings."""
    for key in ('approach_distance_m', 'opening_m'):
        left, right = a.get(key), b.get(key)
        if left is None or right is None:
            # Missing on both sides conveys no distinction. One missing value
            # cannot establish equality to a known parameter.
            if left is not None or right is not None:
                return False
            continue
        try:
            left, right = float(left), float(right)
        except (ValueError, TypeError):
            return False
        if not (math.isfinite(left) and math.isfinite(right)) or abs(left - right) >= 0.001:
            return False
    try:
        ra = np.asarray(a['T_base_tip'], dtype=float)[:3, :3]
        rb = np.asarray(b['T_base_tip'], dtype=float)[:3, :3]
    except (KeyError, ValueError, TypeError, IndexError):
        return False
    if ra.shape != (3, 3) or rb.shape != (3, 3) or not (np.isfinite(ra).all() and np.isfinite(rb).all()):
        return False
    if not (np.allclose(ra.T @ ra, np.eye(3), atol=1e-4) and
            np.allclose(rb.T @ rb, np.eye(3), atol=1e-4) and
            np.isclose(np.linalg.det(ra), 1, atol=1e-4) and
            np.isclose(np.linalg.det(rb), 1, atol=1e-4)):
        return False
    angle = math.acos(float(np.clip((np.trace(ra.T @ rb) - 1) / 2, -1, 1)))
    return angle < DUPLICATE_ANGLE_RAD


def _pose_bucket(direction):
    """(azimuth sector, tilt band) of a unit approach direction.

    The epsilon-guarded floor keeps exact sector boundaries (45 deg steps)
    from falling one ulp into the previous sector, which would starve the
    boundary sector systematically.
    """
    if direction is None:
        return ('na', 'na')
    azimuth = math.atan2(float(direction[1]), float(direction[0])) % (2 * math.pi)
    az_index = int(math.floor(azimuth / (2 * math.pi / AZIMUTH_BUCKETS) + 1e-9)) % AZIMUTH_BUCKETS
    tilt = math.asin(float(max(-1.0, min(1.0, direction[2]))))
    tilt_index = min(TILT_BUCKETS - 1,
                     max(0, int(math.floor((tilt + math.pi / 2)
                                           / (math.pi / TILT_BUCKETS) + 1e-9))))
    return (az_index, tilt_index)


def _bucket_label(key):
    azimuth, tilt, model_id = key
    return f'az{azimuth}/tilt{tilt}/model_{model_id}'


def select_candidates(candidates, limit=MAX_CANDIDATES, existing_rejections=None):
    """Rank, deduplicate and diversify candidates down to ``limit`` entries.

    Returns ``(selected, report)``. ``report`` carries ``input_count``,
    ``selected_count``, ``dropped`` (existing rejections merged with the
    selection drops, each ``{id, reason}``), ``rejected_by_reason``
    histogram, ``bucket_summary`` and ``model_diversity`` so batch summaries
    can attribute every loss. ``existing_rejections`` are earlier rejection
    records (e.g. payload ``rejected_candidates``) kept in the same report.
    """
    if not isinstance(limit, int) or limit < 1:
        raise ValueError('limit must be a positive integer')
    candidates = list(candidates or [])
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError('Each candidate must be an object')
    ranked = sorted(candidates, key=_rank_key)

    # 1. Near-duplicate removal against the already-kept (better-ranked) set.
    kept = []  # (candidate, tip, direction)
    drops = []
    for candidate in ranked:
        tip = _tip_position(candidate)
        direction = _approach_direction(candidate)
        duplicate_of = None
        if tip is not None and direction is not None:
            for prior, prior_tip, prior_direction in kept:
                if prior_tip is None or prior_direction is None:
                    continue
                if (float(np.linalg.norm(tip - prior_tip)) < DUPLICATE_TRANSLATION_M
                        and math.acos(max(-1.0, min(1.0, float(prior_direction @ direction))))
                        < DUPLICATE_ANGLE_RAD
                        and _duplicate_contract_matches(candidate, prior)):
                    duplicate_of = prior
                    break
        if duplicate_of is not None:
            drops.append({'id': candidate.get('id'), 'reason': REASON_DUPLICATE_POSE,
                          'duplicate_of': duplicate_of.get('id')})
        else:
            kept.append((candidate, tip, direction))

    # 2. Round-robin over (azimuth, tilt, model) buckets so no posture bucket
    #    can fill the whole budget with near-identical approaches.
    groups = {}
    for rank, (candidate, _tip, direction) in enumerate(kept):
        key = _pose_bucket(direction) + (candidate.get('model_id'),)
        groups.setdefault(key, []).append((rank, candidate))
    bucket_order = sorted(groups, key=lambda key: min(rank for rank, _ in groups[key]))
    selected = []
    while len(selected) < limit and any(groups[key] for key in bucket_order):
        for key in bucket_order:
            queue = groups[key]
            if queue and len(selected) < limit:
                selected.append(queue.pop(0)[1])
    for key in bucket_order:
        for _rank, candidate in groups[key]:
            drops.append({'id': candidate.get('id'), 'reason': REASON_BUDGET_DIVERSITY,
                          'bucket': _bucket_label(key)})

    dropped = list(existing_rejections or []) + drops
    rejected_by_reason = {}
    for record in dropped:
        reason = str(record.get('reason'))
        rejected_by_reason[reason] = rejected_by_reason.get(reason, 0) + 1
    bucket_summary = {}
    for candidate in selected:
        key = _pose_bucket(_approach_direction(candidate)) + (candidate.get('model_id'),)
        label = _bucket_label(key)
        bucket_summary[label] = bucket_summary.get(label, 0) + 1
    model_diversity = len({candidate.get('model_id') for candidate in selected
                           if candidate.get('model_id') is not None})
    report = {
        'input_count': len(candidates),
        'selected_count': len(selected),
        'dropped': dropped,
        'rejected_by_reason': rejected_by_reason,
        'bucket_summary': bucket_summary,
        'model_diversity': model_diversity,
        'bucket_counts': {'azimuth': AZIMUTH_BUCKETS, 'tilt': TILT_BUCKETS},
        'limit': limit,
    }
    return selected, report
