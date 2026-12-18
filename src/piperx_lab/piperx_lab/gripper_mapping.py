"""Single adapter for gripper opening units and joint mapping (P0-B).

Every quantity in this module has ONE definition and ONE conversion path:

- ``object_width_m``      measured width of the object along the opening axis.
- ``desired_total_open_m`` commanded *total* distance between the two
                          fingertip pads (what GraspNet's width means after
                          adding the network clearance margin).
- ``per_finger_travel_m`` single-finger displacement from the centred jaw;
                          the Piper takes two mirrored prismatic joints, so
                          ``total = 2 * per_finger``.
- ``gripper_joint_m``     the abstract `gripper` joint value, which the
                          simulation maps to ``[total, total/2, -total/2]``.

Units are metres everywhere; millimetres appear only at the logging edge
through :func:`to_mm`. No constant compensation lives here: any measured
correction enters as a versioned, sourced :class:`OpeningCalibration`.
"""
from dataclasses import dataclass

UNIT = 'metres'


class OpeningMappingError(ValueError):
    """Raised when an opening request violates the mapped jaw geometry."""


MAX_TOTAL_OPEN_M = 0.070        # simulated Piper jaw envelope (target width)
MIN_TOTAL_OPEN_M = 0.008


@dataclass
class OpeningCalibration:
    """A measured, sourced correction between commanded and actual opening.

    ``offset_m`` is added to the commanded total opening to obtain the
    expected physical one. It must carry a measurement basis, version and
    applicability range; guessing constants is explicitly forbidden.
    """
    offset_m: float
    version: int
    basis: str                      # how it was measured
    applicable_width_range_m: tuple

    def expected_actual_open_m(self, commanded_total_open_m):
        return commanded_total_open_m + self.offset_m


DEFAULT_CALIBRATION = OpeningCalibration(
    offset_m=0.0, version=0, basis='unmeasured placeholder: identity mapping, '
    'pending P0-B bench measurement', applicable_width_range_m=(0.0, MAX_TOTAL_OPEN_M))


def network_opening_m(predicted_width_m, clearance_m=0.004):
    """Total opening commanded for a network candidate.

    ``clearance_m`` is the GraspNet reserved gap (candidate opening minus the
    predicted object width); it exists so the fingers close onto the object
    without starting in contact. Source: graspnet_adapter.convert_grasps.
    """
    if predicted_width_m is None or predicted_width_m <= 0:
        raise OpeningMappingError('predicted width must be positive')
    return float(predicted_width_m + clearance_m)


def per_finger_travel_m(total_open_m):
    """Single-finger displacement for a commanded total opening."""
    if not MIN_TOTAL_OPEN_M <= total_open_m <= MAX_TOTAL_OPEN_M:
        raise OpeningMappingError(
            f'total opening {total_open_m:.4f} m outside the mapped jaw range '
            f'[{MIN_TOTAL_OPEN_M}, {MAX_TOTAL_OPEN_M}] m')
    return float(total_open_m / 2)


def gripper_joint_positions_m(total_open_m):
    """The three joint values the simulated Piper controller expects:
    [gripper, gripper_joint1, gripper_joint2] = [total, total/2, -total/2]."""
    per = per_finger_travel_m(total_open_m)
    return [float(total_open_m), per, -per]


def joint_feedback_to_total_open_m(gripper_joint1_m, gripper_joint2_m):
    """Reconstruct the measured jaw width from mirrored finger feedback."""
    return float(gripper_joint1_m - gripper_joint2_m)


def to_mm(value_m):
    return round(float(value_m) * 1000.0, 2)
