"""Generate bounded pose variants for simulation research, not robot commands."""
import math

import numpy as np


def pose_variants(candidates):
    """Perturb each valid prediction about its tip; keep the tip-to-TCP transform.

    These are geometric hypotheses, not new GraspNet predictions. They must
    be checked again against the observation and by the motion planner.
    """
    variants = []
    next_id = max((c['id'] for c in candidates), default=-1) + 1
    for angle in (10, -10, 20, -20):
        for axis in (0, 1):
            a = math.radians(angle)
            c, s = math.cos(a), math.sin(a)
            rot = (np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) if axis == 0
                   else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]))
            for parent in candidates:
                if parent.get('rejection_reason'):
                    continue
                tip = np.asarray(parent['T_base_tip'], dtype=float)
                tcp = np.asarray(parent['T_base_tcp'], dtype=float)
                tip_tcp = np.linalg.inv(tip) @ tcp
                new_tip = tip.copy()
                new_tip[:3, :3] = tip[:3, :3] @ rot
                new_tcp = new_tip @ tip_tcp
                pre_tip = new_tip.copy()
                pre_tip[:3, 3] -= float(parent['approach_distance_m']) * new_tip[:3, 2]
                item = dict(parent)
                item.update(id=next_id, kind='graspnet_pose_variant',
                            method='bounded_tip_rotation', parent_candidate_id=parent['id'],
                            parent_graspnet_score=parent.get('score'), score=None,
                            variation_axis='tip_x' if axis == 0 else 'tip_y',
                            variation_degrees=angle, T_base_tip=new_tip.tolist(),
                            T_base_tcp=new_tcp.tolist(),
                            T_base_pregrasp_tcp=(pre_tip @ tip_tcp).tolist(),
                            approach_direction=new_tip[:3, 2].tolist(),
                            contact_point_independently_validated=False)
                item.pop('validation', None)
                item.pop('confidence', None)
                variants.append(item)
                next_id += 1
    return variants
