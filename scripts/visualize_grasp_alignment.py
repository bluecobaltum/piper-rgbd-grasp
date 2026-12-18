#!/usr/bin/env python3
"""Plot a saved simulated GraspNet prediction against the Piper gripper model.

Offline diagnostic only. Does not connect to ROS or send commands.
"""
import argparse
import json
from pathlib import Path
import struct
import sys
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/piperx_lab'))
from piperx_lab.model import installed_gripper_model_path


def stl_triangles(path):
    data = path.read_bytes()
    count = struct.unpack_from('<I', data, 80)[0]
    if len(data) != 84 + 50 * count:
        raise ValueError(f'Expected binary STL: {path}')
    dtype = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attr', '<u2')])
    return np.frombuffer(data, offset=84, dtype=dtype)['vertices'].astype(float)


def transform(points, matrix):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def origin(joint):
    element = joint.find('origin')
    result = np.eye(4)
    result[:3, 3] = [float(x) for x in element.get('xyz', '0 0 0').split()]
    result[:3, :3] = Rotation.from_euler('xyz', [float(x) for x in element.get('rpy', '0 0 0').split()]).as_matrix()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True, type=Path, help='directory containing frame.json and pipeline/')
    p.add_argument('--candidate-id', required=True, type=int)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--zoom', action='store_true', help='Focus on fingers and object; link6 is outside the crop')
    args = p.parse_args()
    run = args.run_dir.resolve()
    payload = json.loads((run / 'pipeline/candidates.json').read_text())
    candidate = next((c for c in payload['candidates'] if c['id'] == args.candidate_id), None)
    if candidate is None:
        p.error('candidate id not found')
    metadata = json.loads((run / 'frame.json').read_text())
    if metadata['sample_stamp'] != payload['sample_stamp']:
        raise ValueError('candidate and frame timestamp mismatch')
    rows = np.load(run / 'pipeline/inference/grasps_all.npy', allow_pickle=False)
    rows = rows[np.argsort(-rows[:, 0], kind='stable')]
    row = rows[candidate['model_id']]
    score, width, height, depth = row[:4]
    T_base_camera = np.asarray(metadata['T_base_camera'])
    T_base_tip = np.asarray(candidate['T_base_tip'])
    T_tip_base = np.linalg.inv(T_base_tip)
    T_base_tcp = np.asarray(candidate['T_base_tcp'])
    T_tip_camera = T_tip_base @ T_base_camera
    grasp_R = row[4:13].reshape(3, 3)
    grasp_center = row[13:16]
    # Original network gripper wire: approach X; jaw axis Y; tip at depth.
    wire = np.array([[depth-.06, -width/2, 0], [depth, -width/2, 0],
                     [depth-.06, width/2, 0], [depth, width/2, 0],
                     [depth-.06, -width/2, 0], [depth-.06, width/2, 0]])
    wire = transform(wire @ grasp_R.T + grasp_center, T_tip_camera)
    with np.load(run / 'frame_object_points.npz', allow_pickle=False) as data:
        cloud = transform(data['points_base'], T_tip_base)
    model_path = installed_gripper_model_path()
    xml = ET.parse(model_path).getroot()
    joints = {joint.get('name'): joint for joint in xml.findall('joint')}
    mesh_dir = model_path.parent.parent.parent / 'agx_gripper/meshes'
    T_tip_link6 = T_tip_base @ T_base_tcp  # current converter uses link6 as TCP
    base = T_tip_link6 @ origin(joints['flange_joint']) @ origin(joints['gripper_base_joint'])
    meshes = []
    for i, sign in ((1, 1), (2, -1)):
        joint = joints[f'gripper_joint{i}']
        shift = np.eye(4)
        shift[:3, 3] = np.asarray([float(x) for x in joint.find('axis').get('xyz').split()]) * sign * candidate['opening_m'] / 2
        pose = base @ origin(joint) @ shift
        meshes.append(transform(stl_triangles(mesh_dir / f'gripper_link{i}.stl'), pose))
    tcp = transform(np.zeros(3), T_tip_link6)
    fig = plt.figure(figsize=(16, 6), layout='constrained')
    fig.suptitle(f"Original GraspNet pose: candidate {candidate['id']}, model {candidate['model_id']} | "
                 f"score {score:.3f}, predicted width {width*1000:.1f} mm, model opening {candidate['opening_m']*1000:.1f} mm", fontsize=12)
    for index, title in enumerate(('GraspNet prediction', 'Piper simulated finger meshes', 'Overlay'), 1):
        ax = fig.add_subplot(1, 3, index, projection='3d')
        ax.scatter(*cloud[::max(1, len(cloud)//1400)].T * 1000, s=1, c='#d06b5d', alpha=.4, label='Observed object')
        if index in (1, 3):
            for pair in ((0, 1), (2, 3), (4, 5)):
                ax.plot(*(wire[list(pair)] * 1000).T, color='#075fdf', lw=3, label='GraspNet jaw' if pair == (0, 1) else None)
        if index in (2, 3):
            for j, mesh in enumerate(meshes):
                ax.add_collection3d(Poly3DCollection(mesh[::3] * 1000, facecolor='#e5a422', edgecolor='none', alpha=.36))
                if j == 0:
                    ax.plot([], [], [], color='#e5a422', lw=6, alpha=.6, label='Piper finger mesh')
        ax.scatter(*([0, 0, 0]), color='#a100cd', s=35, label='Assumed tip reference')
        if not args.zoom:
            ax.scatter(*(tcp * 1000), color='black', s=30, marker='x', label='link6 / TCP')
        for axis, color, name in ((0, '#d82727', 'X'), (1, '#138a38', 'Y'), (2, '#175ddb', 'Z approach')):
            v = np.eye(3)[axis] * 22
            ax.quiver(0, 0, 0, *v, color=color, arrow_length_ratio=.2, linewidth=1.5)
            ax.text(*(v*1.1), name, color=color, fontsize=8)
        ax.set(xlabel='Tip X (mm)', ylabel='Tip Y (mm)', zlabel='Tip Z (mm)', title=title)
        all_points = np.vstack((cloud, wire, tcp.reshape(1, 3), *(m.reshape(-1, 3) for m in meshes))) * 1000
        center = (all_points.min(axis=0) + all_points.max(axis=0)) / 2
        span = max(np.ptp(all_points, axis=0).max() / 2, 50)
        if args.zoom:
            focus = np.vstack((cloud, wire, *(m.reshape(-1, 3) for m in meshes))) * 1000
            center = (focus.min(axis=0) + focus.max(axis=0)) / 2
            span = max(np.ptp(focus, axis=0).max() / 2, 40) * 1.05
        ax.set_xlim(center[0]-span, center[0]+span); ax.set_ylim(center[1]-span, center[1]+span); ax.set_zlim(center[2]-span, center[2]+span)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=23, azim=-58)
        ax.legend(loc='lower left', fontsize=7)
    fig.text(.5, .01, 'Offline visualization of the conversion assumption; no IK, collision, contact or real calibration validation.', ha='center', fontsize=9)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f'Wrote {args.out} | predicted jaw depth {depth*1000:.1f} mm | mesh opening {candidate["opening_m"]*1000:.1f} mm')


if __name__ == '__main__':
    main()
