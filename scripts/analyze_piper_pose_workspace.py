#!/usr/bin/env python3
"""Offline, collision-free kinematic pose slice for one recorded simulator grasp.

This is a bounded numerical search, not a proof of unreachability or a motion
command. Its rotated grasps are diagnostics, not GraspNet predictions.
"""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/piperx_lab'))
from piperx_lab.model import installed_urdf_path


def rigid(xyz, rpy):
    t = np.eye(4)
    t[:3, 3] = xyz
    t[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
    return t


def vector(text):
    return np.array([float(x) for x in text.split()])


def arm(urdf):
    root = ET.parse(urdf).getroot()
    joints = {j.get('name'): j for j in root.findall('joint')}
    transforms, axes, low, high = [], [], [], []
    for index in range(1, 7):
        joint = joints[f'joint{index}']
        origin = joint.find('origin')
        transforms.append(rigid(vector(origin.get('xyz', '0 0 0')), vector(origin.get('rpy', '0 0 0'))))
        axes.append(vector(joint.find('axis').get('xyz', '0 0 1')))
        low.append(float(joint.find('limit').get('lower')))
        high.append(float(joint.find('limit').get('upper')))
    return transforms, axes, np.array(low), np.array(high)


def fk(q, transforms, axes):
    t = np.eye(4)
    for q_i, origin, axis in zip(q, transforms, axes):
        turn = np.eye(4)
        turn[:3, :3] = Rotation.from_rotvec(axis * q_i).as_matrix()
        t = t @ origin @ turn
    return t


def solve(target, starts, transforms, axes, low, high):
    def residual(q):
        t = fk(q, transforms, axes)
        return np.r_[(t[:3, 3] - target[:3, 3]) * 100,
                     Rotation.from_matrix(target[:3, :3].T @ t[:3, :3]).as_rotvec() * 20]

    best = None
    for initial in starts:
        sol = least_squares(residual, np.clip(initial, low + 1e-9, high - 1e-9),
                            bounds=(low, high), max_nfev=150, ftol=1e-8, xtol=1e-8, gtol=1e-8)
        t = fk(sol.x, transforms, axes)
        p = float(np.linalg.norm(t[:3, 3] - target[:3, 3]))
        a = float(np.linalg.norm(Rotation.from_matrix(target[:3, :3].T @ t[:3, :3]).as_rotvec()))
        record = {'position_error_m': p, 'orientation_error_deg': float(np.degrees(a)),
                  'joint_angles_deg': np.degrees(sol.x).tolist(),
                  'minimum_limit_margin_deg': float(np.degrees(np.min(np.minimum(sol.x-low, high-sol.x)))),
                  'numerical_success': bool(p <= .001 and a <= np.deg2rad(1.0)),
                  'weighted_residual': float(np.linalg.norm(residual(sol.x)))}
        if best is None or record['weighted_residual'] < best['weighted_residual'] or (record['numerical_success'] and not best['numerical_success']):
            best = record
        if record['numerical_success']:
            break
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--candidate-id', required=True, type=int)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--starts', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.starts <= 20:
        parser.error('--starts must be 1..20')
    run = args.run_dir.resolve()
    payload = json.loads((run / 'pipeline/candidates_validated.json').read_text())
    c = next(c for c in payload['candidates'] if c['id'] == args.candidate_id)
    metadata = json.loads((run / 'frame.json').read_text())
    model = installed_urdf_path()
    transforms, axes, low, high = arm(model)
    q_current = np.array([metadata['sample_joint_positions_rad'][f'joint{i}'] for i in range(1, 7)])
    # Independently verify FK against the observation's simulated wrist camera.
    mount = rigid([.035, 0, -.045], [3.14157, .19916, 0])
    optical = rigid([0, 0, 0], [-1.5707963, 0, -1.5707963])
    predicted = fk(q_current, transforms, axes) @ mount @ optical
    recorded = np.asarray(metadata['T_base_camera'])
    fk_position_error = float(np.linalg.norm(predicted[:3, 3] - recorded[:3, 3]))
    fk_angle_error = float(np.linalg.norm(Rotation.from_matrix(predicted[:3, :3].T @ recorded[:3, :3]).as_rotvec()))
    if fk_position_error > .001 or fk_angle_error > .01:
        raise ValueError('Independent FK does not match recorded camera transform')
    tip = np.asarray(c['T_base_tip'])
    tcp = np.asarray(c['T_base_tcp'])
    tip_tcp = np.linalg.inv(tip) @ tcp
    rng = np.random.default_rng(403)
    starts = [q_current] + [rng.uniform(low, high) for _ in range(args.starts-1)]
    angles = [-30, -15, 0, 15, 30]
    results = []
    for x in angles:
        for y in angles:
            new_tip = tip.copy()
            new_tip[:3, :3] = tip[:3, :3] @ Rotation.from_euler('xy', [x, y], degrees=True).as_matrix()
            target = new_tip @ tip_tcp
            r = solve(target, starts, transforms, axes, low, high)
            r.update(tip_x_rotation_deg=x, tip_y_rotation_deg=y,
                     target_tcp_position_m=target[:3, 3].tolist())
            results.append(r)
            print(f"x={x:>3}, y={y:>3}: {'found' if r['numerical_success'] else 'not found'}", flush=True)
    stage_results = []
    for name, offset in [('pregrasp', None), ('grasp', [0, 0, 0]),
                         ('lift_vertical_10cm', [0, 0, .1]),
                         ('lift_back_5cm_up_10cm', [-.05, 0, .1])]:
        target = np.array(c['T_base_pregrasp_tcp'] if offset is None else c['T_base_tcp'], dtype=float)
        if offset is not None:
            target[:3, 3] += offset
        r = solve(target, starts, transforms, axes, low, high)
        r.update(stage=name, target_tcp_position_m=target[:3, 3].tolist(), offset_m=offset)
        stage_results.append(r)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {'candidate_id': c['id'], 'model_id': c['model_id'], 'urdf': str(model),
              'sample_tip_position_base_m': tip[:3, 3].tolist(), 'current_joint_angles_deg': np.degrees(q_current).tolist(),
              'joint_limits_deg': np.degrees(np.column_stack((low, high))).tolist(),
              'tip_to_tcp_m': tip_tcp[:3, 3].tolist(), 'fk_camera_check_position_error_m': fk_position_error,
              'fk_camera_check_orientation_error_deg': float(np.degrees(fk_angle_error)),
              'criterion': 'position <= 1 mm and orientation <= 1 degree',
              'starts_per_pose': args.starts, 'collision_checked': False, 'trajectory_checked': False,
              'warning': 'Finite numerical IK search with joint bounds, no collision/contact checks. '
                         'No solution found is not a proof of unreachable. Rotated grasps are diagnostic only.',
              'results': results, 'stage_results': stage_results}
    (args.out / 'pose_slice.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    grid = np.array([r['numerical_success'] for r in results]).reshape(len(angles), len(angles))
    fig, ax = plt.subplots(figsize=(7, 6), layout='constrained')
    ax.imshow(grid.astype(int), origin='lower', cmap=matplotlib.colors.ListedColormap(['#e8a3a0', '#75c898']), vmin=0, vmax=1)
    ax.set_xticks(range(len(angles)), angles); ax.set_yticks(range(len(angles)), angles)
    ax.set(xlabel='Local tip Y rotation (degrees)', ylabel='Local tip X rotation (degrees)',
           title=f'Piper IK pose slice: candidate {c["id"]}\nFixed tip position; joint limits only')
    for i in range(len(angles)):
        for j in range(len(angles)):
            ax.text(j, i, 'found' if grid[i, j] else 'not found', ha='center', va='center', fontsize=8)
    fig.savefig(args.out / 'pose_slice.png', dpi=160)
    print(f"saved {args.out}; found {int(grid.sum())}/{grid.size}")


if __name__ == '__main__':
    main()
