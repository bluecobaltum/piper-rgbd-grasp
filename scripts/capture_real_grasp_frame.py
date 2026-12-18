#!/usr/bin/env python3
"""Capture one C1W frame with timestamp-matched real Piper TF; no control."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from std_msgs.msg import Float32
from tf2_ros import Buffer, TransformListener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/piperx_lab'))
sys.path.insert(0, str(ROOT / 'scripts'))
from diagnose_cylinder_geometry import organized_sdk_cloud
from piperx_lab.camera_target import decode_color, decode_depth
from piperx_lab.handeye import transform_from_ros
from piperx_lab.rgbd_geometry import aligned_frames_valid, color_region_points
from piperx_lab.transforms import load_handeye


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path, help='New local capture directory')
    p.add_argument('--handeye', type=Path, default=ROOT / 'calibration/handeye_result.json')
    p.add_argument('--timeout', type=float, default=30.)
    a = p.parse_args()
    calibration = load_handeye(a.handeye)
    if not calibration['quality_pass']:
        raise ValueError('hand-eye quality check did not pass')
    if a.out.exists():
        raise ValueError('output directory already exists')
    rclpy.init()
    node = rclpy.create_node('real_grasp_frame_capture')
    buffer = Buffer(cache_time=Duration(seconds=5.0))
    listener = TransformListener(buffer, node)
    bundles, joints, depth_range = {}, [], [None]
    def image_callback(kind, msg):
        key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        bundles.setdefault(key, {})[kind] = msg
        while len(bundles) > 20:
            bundles.pop(next(iter(bundles)))
    def joint_callback(msg):
        if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
            return
        values = dict(zip(msg.name, msg.position))
        names = [f'joint{i}' for i in range(1, 7)]
        if all(name in values and np.isfinite(values[name]) for name in names):
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            joints.append((stamp, {name: float(values[name]) for name in names}))
            del joints[:-250]
    for kind, typ, topic in [('cloud', PointCloud2, '/camera/pointcloud'),
                             ('color', Image, '/camera/color/aligned'),
                             ('depth', Image, '/camera/depth'),
                             ('info', CameraInfo, '/camera/info/depth')]:
        node.create_subscription(typ, topic, lambda msg, k=kind: image_callback(k, msg), 10)
    node.create_subscription(Float32, '/camera/depth_range', lambda m: depth_range.__setitem__(0, m.data), 10)
    node.create_subscription(JointState, '/feedback/joint_states', joint_callback, 10)
    reasons = {}
    try:
        end = time.monotonic() + a.timeout
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.02)
            if node.count_publishers('/feedback/joint_states') != 1 or depth_range[0] is None:
                continue
            for key, b in list(bundles.items()):
                if not {'cloud', 'color', 'depth', 'info'} <= b.keys():
                    continue
                stamp = key[0] + key[1] * 1e-9
                age = node.get_clock().now().nanoseconds * 1e-9 - stamp
                if age < 0 or age > .5:
                    continue
                before = [s for s in joints if 0 <= stamp-s[0] <= .1]
                after = [s for s in joints if 0 <= s[0]-stamp <= .1]
                if not before or not after:
                    continue
                qb, qa = before[-1], after[0]
                if max(abs(qb[1][n]-qa[1][n]) for n in qb[1]) > .003:
                    reasons['arm_moved'] = reasons.get('arm_moved', 0)+1
                    continue
                try:
                    if not aligned_frames_valid(b) or b['cloud'].header.frame_id != 'camera_pcl_frame':
                        raise ValueError('unexpected camera frame IDs')
                    tf = buffer.lookup_transform('base_link', 'link6',
                        Time(seconds=key[0], nanoseconds=key[1]))
                    color, depth = decode_color(b['color']), decode_depth(b['depth'])
                    _, mask = color_region_points(color, depth, b['info'], depth_range[0])
                    xyz = organized_sdk_cloud(b['cloud'], depth)
                    a.out.mkdir(parents=True, exist_ok=False)
                    frame = a.out / 'frame.npz'
                    np.savez_compressed(frame, xyz=xyz, color=color, depth=depth, mask=mask,
                        k=np.array(b['info'].k), d=np.array(b['info'].d),
                        range_m=depth_range[0], stamp=np.array(key))
                    cv2.imwrite(str(a.out / 'color.png'), color)
                    meta = {'source': 'real_c1w_synchronized_capture', 'base_frame': 'base_link',
                        'wrist_frame': 'link6', 'camera_frame': 'camera_depth_frame',
                        'pointcloud_frame': 'camera_pcl_frame', 'tf_method': 'exact_timestamp',
                        'sample_stamp': {'sec': key[0], 'nanosec': key[1]},
                        'frame_sha256': hashlib.sha256(frame.read_bytes()).hexdigest(),
                        'handeye_sha256': hashlib.sha256(a.handeye.read_bytes()).hexdigest(),
                        'T_base_link6': transform_from_ros(tf).tolist(),
                        'sample_joint_positions_rad': qb[1],
                        'joint_feedback_offsets_s': [qb[0]-stamp, qa[0]-stamp],
                        'limitations': ['camera timestamp is wrapper host receive time, not exposure time',
                            'camera_pcl_frame is treated as SDK depth XYZ, verify against hardware',
                            'stationary only; not validated for moving acquisition']}
                    (a.out / 'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
                    print(json.dumps({'status': 'captured', 'path': str(a.out), 'target_pixels': int(mask.sum())}))
                    return
                except Exception as exc:
                    label = type(exc).__name__
                    if isinstance(exc, ValueError):
                        label += ': ' + str(exc)[:100]
                        bundles.pop(key, None)
                    reasons[label] = reasons.get(label, 0)+1
        state = {'feedback_publishers': node.count_publishers('/feedback/joint_states'),
                 'joint_samples': len(joints), 'camera_bundles': len(bundles),
                 'depth_range_seen': depth_range[0] is not None, 'rejections': reasons}
        raise RuntimeError('No synchronized usable frame and real feedback/TF: ' + json.dumps(state))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
