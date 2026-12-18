#!/usr/bin/env python3
"""Read-only conversion of synchronized C1W GraspNet output to Piper poses.

Output is research-only: no robot controls, collision checks or real opening
limit are inferred. The frame and transform must be from the same capture.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/piperx_lab'))
from piperx_lab.candidate_selection import select_candidates
from piperx_lab.cylinder_grasp import model_tip_transform
from piperx_lab.grasp_candidate_filter import MAX_CANDIDATES, OpeningLimitProfile
from piperx_lab.graspnet_adapter import convert_grasps, _transform
from piperx_lab.model import installed_gripper_model_path
from piperx_lab.transforms import load_handeye


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def convert(frame, metadata, grasps, handeye_path, model_path):
    meta = json.loads(Path(metadata).read_text())
    handeye = load_handeye(handeye_path)
    if not handeye['quality_pass']:
        raise ValueError('hand-eye quality check did not pass')
    if (meta.get('source') != 'real_c1w_synchronized_capture' or
        meta.get('camera_frame') != 'camera_depth_frame' or
        meta.get('base_frame') != 'base_link' or meta.get('wrist_frame') != 'link6' or
        meta.get('frame_sha256') != digest(frame) or
        meta.get('handeye_sha256') != digest(handeye_path) or
        meta.get('tf_method') != 'exact_timestamp'):
        raise ValueError('frame, calibration or synchronized real capture metadata mismatch')
    sample = meta.get('sample_stamp')
    with np.load(frame, allow_pickle=False) as data:
        if not isinstance(sample, dict) or not np.array_equal(data['stamp'], [sample.get('sec'), sample.get('nanosec')]):
            raise ValueError('frame timestamp does not match metadata')
        xyz, mask = np.asarray(data['xyz']), np.asarray(data['mask'], dtype=bool)
        if xyz.ndim != 3 or xyz.shape[2] != 3 or mask.shape != xyz.shape[:2]:
            raise ValueError('invalid organized cloud or mask')
        target = xyz[mask & np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] > 0)]
    wrist = _transform(meta['T_base_link6'], 'T_base_link6')
    camera = wrist @ handeye['T_wrist_camera']
    rows = np.load(grasps, allow_pickle=False)
    if rows.ndim != 2 or rows.shape[1] != 17:
        raise ValueError('expected Nx17 grasp predictions')
    rows = rows[np.argsort(-rows[:, 0], kind='stable')]
    # 0.2 m is a numerical preview bound, NOT a measured hardware limit.
    candidates, rejected = convert_grasps(rows, camera, model_tip_transform(model_path),
                                          np.eye(4), target, max_opening=.2)
    candidates, selection = select_candidates(candidates, limit=MAX_CANDIDATES)
    return {'source': 'graspnet_real_rgbd_preview', 'frame': 'base_link',
            'sample_stamp': sample, 'T_base_camera': camera.tolist(),
            'frame_sha256': digest(frame), 'handeye_sha256': digest(handeye_path),
            'sample_joint_positions_rad': meta.get('sample_joint_positions_rad'),
            'candidates': candidates, 'rejected_predictions': rejected,
            'selection_report': selection,
            'opening_profile': OpeningLimitProfile.real_piper_unmeasured().to_dict(),
            'status': 'preview_only_not_executable', 'robot_commands_sent': False,
            'collision_checked': False, 'reachability_checked': False,
            'limitations': ['preview bound is not a real gripper limit',
                'Piper/GraspNet fingertip alignment is approximate and unverified on hardware',
                'hand-eye accuracy and captured timestamp need independent verification',
                'no collision, reachability, motion, or contact verification']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frame', type=Path, required=True)
    p.add_argument('--metadata', type=Path, required=True)
    p.add_argument('--grasps', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--handeye', type=Path, default=ROOT / 'calibration/handeye_result.json')
    a = p.parse_args()
    result = convert(a.frame, a.metadata, a.grasps, a.handeye, installed_gripper_model_path())
    with a.out.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'status': result['status'], 'candidate_count': len(result['candidates'])}))


if __name__ == '__main__':
    main()
