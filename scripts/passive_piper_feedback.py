#!/usr/bin/env python3
"""Publish Piper joint feedback from CAN without sending any CAN frames.

Read-only preview helper, not a robot controller. Uses the Piper SDK's
documented 0x2a5-0x2a7 feedback encoding and never enables or moves the arm.
"""
import argparse
import math
import struct
import time

import can
import rclpy
from sensor_msgs.msg import JointState


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--can', default='can0')
    args = p.parse_args()
    rclpy.init()
    node = rclpy.create_node('passive_piper_feedback')
    pub = node.create_publisher(JointState, '/feedback/joint_states', 10)
    bus = can.Bus(interface='socketcan', channel=args.can,
                  can_filters=[{'can_id': n, 'can_mask': 0x7ff, 'extended': False}
                               for n in (0x2a5, 0x2a6, 0x2a7)])
    latest = {}
    try:
        while rclpy.ok():
            frame = bus.recv(timeout=.1)
            if frame is None or frame.arbitration_id not in (0x2a5, 0x2a6, 0x2a7) or frame.dlc != 8:
                continue
            now = time.time()
            if not 0 <= now - frame.timestamp <= .1:
                continue
            latest[frame.arbitration_id] = (frame.timestamp, struct.unpack('>ii', frame.data))
            if len(latest) != 3 or max(now - v[0] for v in latest.values()) > .05:
                continue
            positions = [v * math.pi / 180000. for key in (0x2a5, 0x2a6, 0x2a7)
                         for v in latest[key][1]]
            msg = JointState()
            oldest = min(v[0] for v in latest.values())
            msg.header.stamp.sec = int(oldest)
            msg.header.stamp.nanosec = int((oldest-int(oldest))*1e9)
            msg.name = [f'joint{i}' for i in range(1,7)]
            msg.position = positions
            pub.publish(msg)
            rclpy.spin_once(node, timeout_sec=0)
    finally:
        bus.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
