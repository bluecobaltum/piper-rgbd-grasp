"""Pure checks for synchronizing a mock trajectory controller to real feedback."""
import math

ARM = tuple(f'joint{i}' for i in range(1, 7))


def compare_joint_states(feedback, commanded, required, tolerances):
    """Fail closed for absent, malformed, non-finite or divergent positions."""
    errors = {}
    for name in required:
        if name not in feedback or name not in commanded:
            return False, {'reason': 'missing_joint', 'joint': name}
        actual, target = feedback[name], commanded[name]
        if not math.isfinite(actual) or not math.isfinite(target):
            return False, {'reason': 'nonfinite_position', 'joint': name}
        error = abs(actual - target)
        errors[name] = error
        if error > tolerances[name]:
            return False, {'reason': 'position_mismatch', 'joint': name,
                           'error': error, 'limit': tolerances[name]}
    return True, {'reason': 'matched', 'errors': errors}


def stable_samples(samples, required, tolerance=.005):
    """Require multiple complete measurements within a small observed range."""
    if len(samples) < 3:
        return False
    for name in required:
        try:
            values = [float(sample[name]) for sample in samples]
        except (KeyError, TypeError, ValueError):
            return False
        if not all(math.isfinite(value) for value in values) or max(values) - min(values) > tolerance:
            return False
    return True


class TrajectoryRelayGuard:
    """Latch a bad start/tracking failure until all trajectories end."""
    def __init__(self):
        self.active = False
        self.started = False
        self.blocked = False

    def set_active(self, active):
        if not active:
            self.started = False
            self.blocked = False
        self.active = bool(active)

    def accept(self, feedback, command, feedback_age_s, command_age_s):
        if not self.active:
            return False, {'reason': 'no_active_trajectory'}
        if self.blocked:
            return False, {'reason': 'latched_until_trajectory_finishes'}
        if not (math.isfinite(feedback_age_s) and math.isfinite(command_age_s)
                and 0 <= feedback_age_s <= .5 and 0 <= command_age_s <= .5):
            self.blocked = True
            return False, {'reason': 'stale_feedback_or_command'}
        names = ARM + ('gripper',)
        arm_limit = .10 if self.started else .025
        gripper_limit = .008 if self.started else .002
        limits = {name: (gripper_limit if name == 'gripper' else arm_limit) for name in names}
        good, detail = compare_joint_states(feedback, command, names, limits)
        if not good:
            self.blocked = True
            return False, detail
        self.started = True
        return True, detail
