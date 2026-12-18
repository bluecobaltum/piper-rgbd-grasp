#!/usr/bin/env python3
"""Fail-closed joint-state relay for trajectory experiments.

The output topic must be the ONLY remapped joint-command input of the driver;
never point the driver at the raw mock-controller state topic. No messages are
forwarded unless --forward is explicitly supplied and an action is active.
Stopping this process stops publication; it is not an emergency stop.
"""
import argparse
import math
import os
from pathlib import Path
import sys
import time

import rclpy
from action_msgs.msg import GoalStatusArray
from action_msgs.srv import CancelGoal
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/piperx_lab'))
from piperx_lab.real_control_safety import TrajectoryRelayGuard


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--forward', action='store_true', help='Forward checked commands; default is observation only')
    p.add_argument('--control-lease', action='store_true', help='Require an acknowledged driver control lease')
    p.add_argument('--isolated-test', action='store_true', help='Permit forwarding without a driver lease only in domain 188')
    args = p.parse_args()
    if args.forward and not args.control_lease and not (args.isolated_test and os.environ.get('ROS_DOMAIN_ID') == '188'):
        p.error('--forward requires --control-lease except in isolated test domain 188')
    rclpy.init()
    node = rclpy.create_node('guarded_joint_relay')
    pub = node.create_publisher(JointState, '/safe_control/joint_states', 10)
    guard = TrajectoryRelayGuard()
    states = {'/arm_controller/follow_joint_trajectory/_action/status': False,
              '/gripper_controller/follow_joint_trajectory/_action/status': False}
    feedback = {'value': {}, 'received': None, 'stamp': None}
    last = {'reason': None}
    lease = {'desired': False, 'ack': False, 'ack_time': 0., 'pending': None,
             'last_request': 0., 'last_good_command': 0., 'cancelled': False}
    gate = node.create_client(SetBool, '/control_enable') if args.control_lease else None
    cancel = {topic: node.create_client(CancelGoal, topic.replace('/status', '/cancel_goal'))
              for topic in states}

    def on_feedback(msg):
        if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
            feedback.update(value={}, received=None, stamp=None)
            return
        feedback.update(value=dict(zip(msg.name, msg.position)), received=time.monotonic(),
                        stamp=msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)

    def on_status(msg, topic):
        states[topic] = any(s.status in (1, 2, 3) for s in msg.status_list)
        guard.set_active(any(states.values()))
        if not guard.active:
            lease['desired'] = False
            lease['cancelled'] = False

    def cancel_active():
        if lease['cancelled'] or not args.forward:
            return
        lease['cancelled'] = True
        for topic, active in states.items():
            if active and cancel[topic].service_is_ready():
                cancel[topic].call_async(CancelGoal.Request())

    def renew_lease():
        if gate is None or not args.forward:
            return
        now = time.monotonic()
        if lease['desired'] and (now - lease['last_good_command'] > .3 or
                                 feedback['received'] is None or now - feedback['received'] > .5):
            lease['desired'] = False
            lease['ack'] = False
            guard.blocked = guard.active
            cancel_active()
        if lease['pending'] is not None or not gate.service_is_ready():
            return
        if not lease['desired'] and not lease['ack'] and now - lease['last_request'] < 1.:
            return
        requested = bool(lease['desired'])
        request = SetBool.Request(data=requested)
        future = gate.call_async(request)
        lease['pending'] = future
        lease['last_request'] = now
        def done(f):
            lease['pending'] = None
            try:
                accepted = bool(f.result().success)
            except Exception:
                accepted = False
            lease['ack'] = accepted and requested and lease['desired']
            if lease['ack']:
                lease['ack_time'] = time.monotonic()
            elif requested and not accepted:
                guard.blocked = guard.active
                lease['desired'] = False
                cancel_active()
            if requested != lease['desired']:
                renew_lease()
        future.add_done_callback(done)

    if gate is not None:
        node.create_timer(.1, renew_lease)

    def on_command(msg):
        now = time.monotonic()
        ros_now = node.get_clock().now().nanoseconds * 1e-9
        command_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
            command = {}
        else:
            command = dict(zip(msg.name, msg.position))
        feedback_age = (max(now - feedback['received'], ros_now - feedback['stamp'])
                        if feedback['received'] is not None and feedback['stamp'] is not None else math.inf)
        command_age = ros_now - command_stamp
        if (node.count_publishers('/control/joint_states') != 1 or
                node.count_publishers('/feedback/joint_states') != 1):
            guard.blocked = guard.active
            allowed, detail = False, {'reason': 'unexpected_publisher_count'}
        else:
            allowed, detail = guard.accept(feedback['value'], command, feedback_age, command_age)
        if detail['reason'] != last['reason']:
            node.get_logger().info('Relay decision: ' + detail['reason'])
            last['reason'] = detail['reason']
        lease['desired'] = bool(allowed)
        if allowed:
            lease['last_good_command'] = now
        if guard.blocked:
            cancel_active()
        lease_valid = (gate is None or (lease['ack'] and now - lease['ack_time'] < .35))
        if allowed and args.forward and lease_valid:
            pub.publish(msg)

    node.create_subscription(JointState, '/feedback/joint_states', on_feedback, 10)
    node.create_subscription(JointState, '/control/joint_states', on_command, 10)
    for topic in states:
        node.create_subscription(GoalStatusArray, topic, lambda m, t=topic: on_status(m, t), 10)
    node.get_logger().info('Guarded relay started; forwarding ' + ('enabled' if args.forward else 'disabled (dry run)'))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
