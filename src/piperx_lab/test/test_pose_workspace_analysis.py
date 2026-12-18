import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[3] / 'scripts/analyze_piper_pose_workspace.py'
spec = importlib.util.spec_from_file_location('pose_workspace_analysis', SCRIPT)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_numerical_solver_recovers_a_known_reachable_pose():
    transforms = [np.eye(4) for _ in range(6)]
    for i in range(1, 6):
        transforms[i][:3, 3] = [.12, .01, .03]
    axes = [np.eye(3)[i % 3] for i in range(6)]
    q = np.array([.2, -.3, .4, -.1, .25, -.2])
    low, high = np.full(6, -2.0), np.full(6, 2.0)
    target = analysis.fk(q, transforms, axes)
    result = analysis.solve(target, [q], transforms, axes, low, high)
    assert result['numerical_success']
    assert result['position_error_m'] < 1e-6
    assert result['orientation_error_deg'] < 1e-4
