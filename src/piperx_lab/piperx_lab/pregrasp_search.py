"""Bounded simulation-only pregrasp hypotheses around unchanged grasp poses."""
import numpy as np


def spatial_pregrasps(candidates, limit=40):
    """Keep one original per grasp, then sample above/side offsets round-robin.

    This only generates hypotheses. The planning scene, collisions and full
    approach still require independent checking. The final grasp is unchanged.
    """
    by_model = {}
    for candidate in candidates:
        by_model.setdefault(candidate['model_id'], candidate)
    originals = list(by_model.values())[:limit]
    output = [dict(c, pregrasp_search='original') for c in originals]
    next_id = max((c['id'] for c in candidates), default=-1) + 1
    offsets = [(0, 0, .06), (.04, 0, .04), (-.04, 0, .04),
               (0, .04, .04), (0, -.04, .04), (0, 0, .03)]
    for offset in offsets:
        for candidate in originals:
            if len(output) >= limit:
                return output
            target = np.asarray(candidate['T_base_tcp'], dtype=float)
            pre = target.copy()
            pre[:3, 3] += offset
            direction = -np.asarray(offset) / np.linalg.norm(offset)
            item = dict(candidate)
            item.update(id=next_id, parent_candidate_id=candidate['id'],
                        pregrasp_search='spatial', pregrasp_offset_base_m=list(offset),
                        T_base_pregrasp_tcp=pre.tolist(),
                        approach_distance_m=float(np.linalg.norm(offset)),
                        approach_direction=direction.tolist())
            item.pop('validation', None)
            item.pop('confidence', None)
            output.append(item)
            next_id += 1
    return output
