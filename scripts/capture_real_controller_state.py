#!/usr/bin/env python3
"""Capture stable real feedback to initialize an isolated mock controller.

Read-only: publishes no commands and changes no enable state.
"""
import argparse
import math
from pathlib import Path
import sys
import time

import rclpy
from sensor_msgs.msg import JointState
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/piperx_lab'))
from piperx_lab.model import installed_urdf_path, read_joint_limits
from piperx_lab.real_control_safety import ARM, stable_samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--timeout', type=float, default=8.)
    args = p.parse_args()
    if args.out.exists():
        p.error('output exists; use a new path')
    names = ARM + ('gripper',)
    limits = read_joint_limits(installed_urdf_path())
    rclpy.init()
    node = rclpy.create_node('piper_initial_feedback_snapshot')
    samples = []

    def receive(msg):
        if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
            return
        now = node.get_clock().now().nanoseconds * 1e-9
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if not math.isfinite(stamp) or not 0 <= now - stamp <= .5:
            return
        sample = dict(zip(msg.name, msg.position))
        if not all(name in sample and math.isfinite(sample[name]) for name in names):
            return
        if any(not lo <= sample[name] <= hi for name, (lo, hi) in limits.items()):
            return
        if not 0 <= sample['gripper'] <= .1:
            return
        samples.append((time.monotonic(), sample))
        del samples[:-50]

    node.create_subscription(JointState, '/feedback/joint_states', receive, 10)
    end = time.monotonic() + args.timeout
    try:
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.1)
            recent_pairs = [(t, s) for t, s in samples if time.monotonic() - t <= .65]
            recent = [s for _, s in recent_pairs]
            if (len(recent) >= 5 and recent_pairs[-1][0] - recent_pairs[0][0] >= .2
                    and stable_samples(recent, names, .003)):
                template = ROOT / 'src/agx_arm_ros/src/agx_arm_moveit/config/initial_positions.yaml'
                data = yaml.safe_load(template.read_text())
                for name in names:
                    data['initial_positions'][name] = float(recent[-1][name])
                with args.out.open('x') as f:
                    yaml.safe_dump(data, f)
                print('Captured stable feedback for six arm joints and gripper')
                return 0
        raise RuntimeError('No fresh, stable, complete feedback within the model limits')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
