from types import SimpleNamespace

from agx_arm_ctrl.agx_arm_ctrl_single_node import AgxArmRosNode


class Logger:
    def warn(self, *_):
        pass

    def info(self, *_):
        pass


class DriverStub:
    _check_can_control = AgxArmRosNode._check_can_control
    _control_gate_callback = AgxArmRosNode._control_gate_callback

    def __init__(self):
        self.control_gate_lease_s = .75
        self._control_gate_deadline = 0.
        self.control_enabled = False
        self.control_ready = True
        self.enable_flag = True
        self._control_gate_block_logged = False

    def _check_arm_ready(self):
        return True

    def get_logger(self):
        return Logger()


def test_driver_lease_expires_without_renewal(monkeypatch):
    import agx_arm_ctrl.agx_arm_ctrl_single_node as driver
    now = [10.]
    monkeypatch.setattr(driver.time, 'monotonic', lambda: now[0])
    node = DriverStub()
    assert not node._check_can_control()
    node._control_gate_callback(SimpleNamespace(data=True), SimpleNamespace())
    assert node._check_can_control()
    now[0] += .76
    assert not node._check_can_control()
    assert not node.control_enabled
