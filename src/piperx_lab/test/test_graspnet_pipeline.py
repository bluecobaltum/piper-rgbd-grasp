"""Offline entry point must reject mixed inputs and never execute hardware."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / 'scripts/graspnet_pipeline.py'


def make_frame(path, *, empty=False):
    xyz = np.zeros((20, 20, 3), np.float32)
    xyz[:, :, 2] = .5
    xyz[:, :, 0] = np.arange(20) * .001
    mask = np.zeros((20, 20), bool)
    if not empty:
        mask[5:15, 5:15] = True
    np.savez(path, xyz=xyz, color=np.zeros_like(xyz, dtype=np.uint8), mask=mask,
             stamp=np.array([10, 0]))


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, timeout=30)


def test_real_replay_clearly_never_marks_robot_validation(tmp_path):
    frame = tmp_path / 'frame.npz'
    preds = tmp_path / 'pred.npy'
    output = tmp_path / 'result'
    make_frame(frame)
    np.save(preds, np.zeros((1, 17), np.float32))
    result = run('--source', 'real', '--frame', frame, '--out', output,
                 '--replay-predictions', preds)
    assert result.returncode == 0, result.stderr
    data = json.loads((output / 'summary.json').read_text())
    assert data['status'] == 'predictions_unvalidated'
    assert data['inference_mode'] == 'recorded_predictions'
    assert data['prediction_frame_provenance'] == 'unverified_external_file'
    assert not data['robot_commands_sent'] and not data['collision_checked']
    assert not data['reachability_checked']


def test_invalid_frame_fails_before_inference(tmp_path):
    frame, output = tmp_path / 'frame.npz', tmp_path / 'result'
    make_frame(frame, empty=True)
    result = run('--source', 'real', '--frame', frame, '--out', output)
    assert result.returncode != 0
    data = json.loads((output / 'summary.json').read_text())
    assert data['stage'] == 'frame' and data['status'] == 'failed'
    assert not data['robot_commands_sent']


def test_mismatched_sim_observation_never_runs_inference(tmp_path):
    frame, output = tmp_path / 'frame.npz', tmp_path / 'result'
    metadata, observation = tmp_path / 'frame.json', tmp_path / 'obs.json'
    make_frame(frame)
    metadata.write_text(json.dumps({'sample_stamp': {'sec': 10, 'nanosec': 0}}))
    observation.write_text(json.dumps({'status': 'ok', 'stamp': {'sec': 11, 'nanosec': 0}}))
    result = run('--source', 'gazebo', '--frame', frame, '--metadata', metadata,
                 '--observation', observation, '--out', output)
    assert result.returncode != 0
    data = json.loads((output / 'summary.json').read_text())
    assert data['status'] == 'failed' and 'timestamp' in data['errors'][0]
    assert 'inference' not in data['stages'] and not data['robot_commands_sent']


def test_output_directory_is_not_overwritten(tmp_path):
    frame, output = tmp_path / 'frame.npz', tmp_path / 'result'
    make_frame(frame)
    output.mkdir()
    (output / 'sentinel').write_text('keep')
    result = run('--source', 'real', '--frame', frame, '--out', output)
    assert result.returncode != 0
    assert (output / 'sentinel').read_text() == 'keep'


def test_mismatched_transform_never_runs_inference(tmp_path):
    frame, output = tmp_path / 'frame.npz', tmp_path / 'result'
    metadata, observation = tmp_path / 'frame.json', tmp_path / 'obs.json'
    make_frame(frame)
    transform = np.eye(4)
    metadata.write_text(json.dumps({'sample_stamp': {'sec': 10, 'nanosec': 0},
        'base_frame': 'base_link', 'camera_frame': 'camera_depth_frame',
        'T_base_camera': transform.tolist()}))
    transform[0, 3] = .1
    observation.write_text(json.dumps({'status': 'ok', 'stamp': {'sec': 10, 'nanosec': 0},
        'base_frame': 'base_link', 'camera_frame': 'camera_depth_frame',
        'T_base_camera': transform.tolist()}))
    result = run('--source', 'gazebo', '--frame', frame, '--metadata', metadata,
                 '--observation', observation, '--out', output)
    assert result.returncode != 0
    data = json.loads((output / 'summary.json').read_text())
    assert 'transform' in data['errors'][0] and 'inference' not in data['stages']


def test_planning_preview_refuses_real_and_unverified_predictions(tmp_path):
    frame, preds = tmp_path / 'frame.npz', tmp_path / 'pred.npy'
    make_frame(frame)
    np.save(preds, np.zeros((1, 17), np.float32))
    real = run('--source', 'real', '--frame', frame, '--out', tmp_path / 'real', '--plan-sim')
    assert real.returncode != 0 and not (tmp_path / 'real').exists()
    sim = run('--source', 'gazebo', '--frame', frame, '--out', tmp_path / 'sim',
              '--metadata', tmp_path / 'm.json', '--observation', tmp_path / 'o.json',
              '--plan-sim', '--replay-predictions', preds)
    assert sim.returncode != 0 and not (tmp_path / 'sim').exists()



def test_preview_rejects_invalid_arguments_before_starting(tmp_path):
    script = ROOT / 'scripts/graspnet_sim_preview.py'
    result = subprocess.run([sys.executable, str(script), '--roi-padding', '-1',
                             '--out', str(tmp_path / 'out')], cwd=ROOT,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert not (tmp_path / 'out').exists()
