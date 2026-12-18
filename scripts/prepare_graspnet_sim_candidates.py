#!/usr/bin/env python3
"""Convert a single simulated RGB-D grasp inference to Piper candidates.

Inputs must be camera observations; this program never reads Gazebo truth.
It writes a local planning artifact and does not send ROS commands.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/piperx_lab'))
from piperx_lab.graspnet_adapter import convert_grasps
from piperx_lab.cylinder_grasp import model_tip_transform
from piperx_lab.model import installed_gripper_model_path
from piperx_lab.candidate_selection import select_candidates
from piperx_lab.grasp_candidate_filter import MAX_CANDIDATES, OpeningLimitProfile
from piperx_lab.grasp_candidates import apply_revalidation
from piperx_lab.object_observation import SOURCE as GENERIC_SOURCE, read_ply
from piperx_lab.pregrasp_search import spatial_pregrasps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frame', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--grasps', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-model-grasps', type=int, default=13)
    parser.add_argument('--observation', type=Path, help='Optionally validate all original candidates before applying the budget')
    parser.add_argument('--spatial-pregrasp', action='store_true', help='Sample alternative pregrasps; simulated planning only')
    args = parser.parse_args()
    if not 1 <= args.max_model_grasps <= 1000:
        parser.error('max-model-grasps must be 1..1000')
    metadata = json.loads(args.metadata.read_text())
    stamp = metadata['sample_stamp']
    joints = metadata['sample_joint_positions_rad']
    transform = metadata['T_base_camera']
    if (metadata.get('source') != 'gazebo_simulated_rgbd' or
            metadata.get('base_frame') != 'base_link' or
            metadata.get('tf_latest_fallback') is not False or
            not np.isfinite(metadata.get('tf_lag_s', float('nan'))) or
            metadata['tf_lag_s'] > 0.05):
        raise ValueError('Expected simulation camera TF at the image timestamp')
    with np.load(args.frame, allow_pickle=False) as data:
        xyz, mask = np.asarray(data['xyz']), np.asarray(data['mask'], dtype=bool)
        if xyz.ndim != 3 or xyz.shape[2] != 3 or mask.shape != xyz.shape[:2]:
            raise ValueError('Invalid camera point cloud or observed target mask')
        if not np.array_equal(np.asarray(data['stamp']), [stamp['sec'], stamp['nanosec']]):
            raise ValueError('Frame and transform metadata have different timestamps')
        target_points = xyz[mask & np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] > 0)]
    rows = np.load(args.grasps, allow_pickle=False)
    if rows.ndim != 2 or rows.shape[1] != 17:
        raise ValueError('Expected Nx17 GraspNet predictions')
    rows = rows[np.argsort(-rows[:, 0], kind='stable')]
    candidates, rejected = convert_grasps(rows, transform,
        model_tip_transform(installed_gripper_model_path()), np.eye(4), target_points)
    # Keep every approach distance per chosen model grasp, then bound the
    # payload with the shared selector (near-duplicate removal + pose
    # diversity) so the executor's 1-to-40 contract holds by construction
    # instead of aborting downstream. With max-model-grasps=13 x 5 distances
    # the raw set can reach 65 entries, hence the explicit bound.
    model_ids = list(dict.fromkeys(c['model_id'] for c in candidates))[:args.max_model_grasps]
    candidates = [c for c in candidates if c['model_id'] in model_ids]
    early_validation = None
    if args.observation:
        obs = json.loads(args.observation.read_text())
        if (obs.get('source') != GENERIC_SOURCE or obs.get('status') != 'ok'
                or obs.get('base_frame') != 'base_link' or obs.get('stamp') != stamp
                or not np.allclose(np.asarray(obs['T_base_camera']), np.asarray(transform), atol=1e-8)):
            raise ValueError('observation must match the camera frame and timestamp')
        with np.load(args.observation.parent / obs['points_base_path'], allow_pickle=False) as cloud_data:
            cloud = np.asarray(cloud_data['points_base'], dtype=float)
        hull = None
        if obs.get('convex_hull_path'):
            hull, _ = read_ply(args.observation.parent / obs['convex_hull_path'])
        checked = apply_revalidation(candidates, cloud, hull_vertices=hull,
                                     table_height_m=(obs.get('quality') or {}).get('table_height_m'))
        candidates = [c for c in checked if not c.get('rejection_reason')]
        early_validation = {'checked': len(checked), 'passed': len(candidates),
                            'model_count_passed': len({c['model_id'] for c in candidates}),
                            'rejected_by_reason': {reason: sum(c.get('rejection_reason') == reason for c in checked)
                                for reason in sorted({c['rejection_reason'] for c in checked if c.get('rejection_reason')})}}
    opening_profile = OpeningLimitProfile.simulation_gazebo_tested()
    if args.spatial_pregrasp:
        if not args.observation:
            parser.error('--spatial-pregrasp requires --observation')
        candidates = spatial_pregrasps(candidates, limit=MAX_CANDIDATES)
        candidates = apply_revalidation(candidates, cloud, hull_vertices=hull,
                                        table_height_m=(obs.get('quality') or {}).get('table_height_m'))
        candidates = [c for c in candidates if not c.get('rejection_reason')]
    candidates, selection_report = select_candidates(candidates, limit=MAX_CANDIDATES)
    result = {'source': 'graspnet_sim_rgbd', 'frame': 'base_link',
              'sample_stamp': stamp, 'sample_joint_positions_rad': joints,
              'T_base_camera': transform, 'candidate_source': str(args.grasps),
              'frame_source': str(args.frame), 'observed_target_points': len(target_points),
              'model_predictions': len(rows), 'rejected_predictions': rejected,
              'candidates': candidates,
              'selection_report': selection_report,
              'early_revalidation': early_validation,
              'opening_profile': opening_profile.to_dict(),
              'limitations': ['Piper gripper and GraspNet model differ; geometry alignment is approximate',
                              'not a contact or motion plan validation']}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'model_predictions': len(rows), 'candidate_variants': len(candidates),
                      'rejected_predictions': len(rejected),
                      'selection_dropped': len(selection_report['dropped']),
                      'model_diversity': selection_report['model_diversity']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
