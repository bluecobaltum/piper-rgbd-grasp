from piperx_lab.real_control_safety import ARM, TrajectoryRelayGuard, compare_joint_states, stable_samples


def test_comparison_rejects_zero_target_stale_shape_and_nan():
    names = ('joint1', 'gripper')
    limits = {'joint1': .025, 'gripper': .002}
    feedback = {'joint1': .4, 'gripper': .05}
    assert not compare_joint_states(feedback, {'joint1': 0., 'gripper': 0.}, names, limits)[0]
    assert not compare_joint_states(feedback, {'joint1': .4}, names, limits)[0]
    assert not compare_joint_states(feedback, {'joint1': float('nan'), 'gripper': .05}, names, limits)[0]
    assert compare_joint_states(feedback, {'joint1': .401, 'gripper': .051}, names, limits)[0]


def test_startup_measurement_requires_complete_still_samples():
    names = ('joint1', 'joint2')
    assert stable_samples([{'joint1': .1, 'joint2': .2}] * 3, names)
    assert not stable_samples([{'joint1': .1, 'joint2': .2}] * 2, names)
    assert not stable_samples([{'joint1': .1}] * 3, names)
    assert not stable_samples([{'joint1': .1, 'joint2': .2},
                               {'joint1': .1, 'joint2': .22},
                               {'joint1': .1, 'joint2': .2}], names)


def test_relay_latches_bad_start_and_stale_feedback_until_goal_ends():
    feedback = {name: .2 for name in ARM}
    feedback['gripper'] = .04
    command = dict(feedback)
    guard = TrajectoryRelayGuard()
    assert not guard.accept(feedback, command, 0., 0.)[0]
    guard.set_active(True)
    zero = {name: 0. for name in feedback}
    assert guard.accept(feedback, zero, 0., 0.)[1]['reason'] == 'position_mismatch'
    assert not guard.accept(feedback, command, 0., 0.)[0]
    guard.set_active(False)
    guard.set_active(True)
    assert guard.accept(feedback, command, .01, .01)[0]
    assert not guard.accept(feedback, command, .6, .01)[0]
    assert not guard.accept(feedback, command, .01, .01)[0]
    guard.set_active(False)
    guard.set_active(True)
    assert guard.accept(feedback, command, .01, .01)[0]


def test_relay_blocks_excessive_tracking_error():
    feedback = {name: .2 for name in ARM}
    feedback['gripper'] = .04
    guard = TrajectoryRelayGuard()
    guard.set_active(True)
    assert guard.accept(feedback, dict(feedback), 0., 0.)[0]
    command = dict(feedback)
    command['joint5'] += .11
    assert guard.accept(feedback, command, 0., 0.)[1]['reason'] == 'position_mismatch'
