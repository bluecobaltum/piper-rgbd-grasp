"""Pure closed-loop approach decisions and support-point merging. Zero ROS.

``decide_approach_continuation`` is the single decision point for what the
closed-loop executor does after one approach-segment perception update.
Keeping it pure means the safety branches (CONTINUE / REPLAN / SUSPEND /
ABORT) are unit-testable without a ROS or Gazebo runtime.

``merge_support_points`` unions the fused multi-view voxel centers into the
current-frame revalidation point set, so candidates are revalidated against
everything the object model knows, not only the newest single view.
"""
import numpy as np

# Fusion grid; kept identical to piperx_lab.observation_fusion.VOXEL_M so a
# fused voxel either survives dedup whole or is dropped whole. Duplicated
# here (instead of imported) so this module stays dependency-free for tests
# that load it without the piperx_lab package on sys.path.
FUSION_VOXEL_M = 0.0025

ACTIONS = ('CONTINUE', 'REPLAN', 'SUSPEND', 'ABORT')


def decide_approach_continuation(last_center, update, displacement_threshold_m,
                                 neighborhood_radius, fresh_candidate_centers):
    """Decide how to continue the approach after one perception update.

    Parameters
    ----------
    last_center : (3,) array-like
        Target OBB center the current plan was built on (base frame).
    update : dict or None
        Perception response; ``None`` or a response without an
        ``observation`` means this segment produced no usable perception.
    displacement_threshold_m : float
        Hysteresis bound: an XY displacement of the target center at or
        below this value is treated as per-frame noise (CONTINUE).
    neighborhood_radius : float
        Radius used upstream to decide which candidates support the new
        center (only passed through for provenance/reason strings).
    fresh_candidate_centers : sequence of (3,) array-like
        Centers of candidates that support the new target position; empty
        when the target moved but nothing supports the new position.

    Returns ``{'action': ..., 'reason': ..., 'displacement_m': ...}``:

    - SUSPEND  -- no usable observation this segment; the caller must
      re-observe once and suspend the approach if that also fails.
    - CONTINUE -- displacement within hysteresis; keep the current plan.
    - REPLAN   -- target moved beyond hysteresis AND fresh candidates
      support the new position; the caller re-derives the grasp.
    - ABORT    -- target moved beyond hysteresis but no fresh candidate
      supports it: no evidence to continue the old approach, and none to
      invent a new one.
    """
    observation = (update or {}).get('observation') if isinstance(update, dict) else None
    if not observation or 'obb_center_base_m' not in observation:
        return {'action': 'SUSPEND', 'reason': 'perception_update_missing',
                'displacement_m': None, 'neighborhood_radius_m': neighborhood_radius}
    new_center = np.asarray(observation['obb_center_base_m'], dtype=float)
    last = np.asarray(last_center, dtype=float)
    if new_center.shape != (3,) or last.shape != (3,) or \
            not (np.all(np.isfinite(new_center)) and np.all(np.isfinite(last))):
        return {'action': 'SUSPEND', 'reason': 'observation_center_invalid',
                'displacement_m': None, 'neighborhood_radius_m': neighborhood_radius}
    displacement = float(np.linalg.norm(new_center[:2] - last[:2]))
    if displacement <= float(displacement_threshold_m):
        return {'action': 'CONTINUE', 'reason': 'displacement_within_hysteresis',
                'displacement_m': round(displacement, 6),
                'neighborhood_radius_m': neighborhood_radius}
    centers = list(fresh_candidate_centers or [])
    if centers:
        return {'action': 'REPLAN', 'reason': 'target_moved_with_fresh_candidates',
                'displacement_m': round(displacement, 6),
                'fresh_candidate_count': len(centers),
                'neighborhood_radius_m': neighborhood_radius}
    return {'action': 'ABORT', 'reason': 'no_evidence',
            'detail': 'target moved but no fresh candidate supports the new position',
            'displacement_m': round(displacement, 6),
            'neighborhood_radius_m': neighborhood_radius}


def merge_support_points(current_points_base, fused_points_base,
                         voxel_m=FUSION_VOXEL_M, max_fused_points=20000):
    """Union fused voxel centers into the current-frame support set.

    The current-frame points are kept verbatim (their density and ordering
    are the pre-existing revalidation behaviour); only fused voxels whose
    grid cell holds no current-frame point are appended, so the merge is
    additive and deduplicated on the fusion grid. Returns
    ``(merged_points, fused_added)``.
    """
    current = np.asarray(current_points_base, dtype=float)
    if current.ndim != 2 or current.shape[1] != 3:
        raise ValueError('current support points must be Nx3')
    if fused_points_base is None:
        return current, 0
    fused = np.asarray(fused_points_base, dtype=float)
    if fused.size == 0:
        return current, 0
    if fused.ndim != 2 or fused.shape[1] != 3:
        raise ValueError('fused support points must be Nx3')
    fused = fused[np.all(np.isfinite(fused), axis=1)][:max_fused_points]
    if not len(fused):
        return current, 0
    if not len(current):
        return fused.copy(), len(fused)
    covered = {tuple(key) for key in np.round(current / voxel_m).astype(np.int64)}
    added = [point for point, key in
             zip(fused, np.round(fused / voxel_m).astype(np.int64))
             if tuple(key) not in covered]
    if not added:
        return current, 0
    return np.vstack((current, np.asarray(added, dtype=float))), len(added)
