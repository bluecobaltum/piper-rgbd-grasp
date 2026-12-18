#!/usr/bin/env python3
"""Read-only check that real feedback and controller state are synchronized."""
import argparse
import math
from pathlib import Path
import sys
import time

import rclpy
from sensor_msgs.msg import JointState

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/piperx_lab'))
from piperx_lab.real_control_safety import ARM, compare_joint_states


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--timeout', type=float, default=8.)
    args = p.parse_args()
    rclpy.init()
    node = rclpy.create_node('piper_controller_sync_check')
    states = {}
    def receive(label, msg):
        if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        states[label] = (time.monotonic(), stamp, dict(zip(msg.name, msg.position)))
    for label, topic in [('real', '/feedback/joint_states'), ('controller', '/control/joint_states')]:
        node.create_subscription(JointState, topic, lambda msg, label=label: receive(label, msg), 10)
    names = ARM + ('gripper',)
    tolerance = {name: (.002 if name == 'gripper' else .025) for name in names}
    end = time.monotonic() + args.timeout
    stable_from = None
    try:
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.05)
            now = time.monotonic()
            ros_now = node.get_clock().now().nanoseconds * 1e-9
            ready = all(label in states and now-states[label][0] <= .5 and
                        math.isfinite(states[label][1]) and 0 <= ros_now-states[label][1] <= .5
                        for label in ('real', 'controller'))
            if ready:
                matched, detail = compare_joint_states(states['real'][2], states['controller'][2], names, tolerance)
                if matched:
                    stable_from = stable_from or now
                    if now-stable_from >= .3:
                        print('Real feedback and controller targets match; no trajectory command sent')
                        return 0
                else:
                    stable_from = None
            else:
                stable_from = None
        raise RuntimeError('Could not confirm fresh matching feedback/controller targets; control remains blocked')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
