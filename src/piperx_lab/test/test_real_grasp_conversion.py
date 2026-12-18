"""Real conversion is frame-bound and always stays non-executable."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('real_candidates', ROOT / 'scripts/prepare_graspnet_real_candidates.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
MODEL = ROOT / 'src/agx_arm_ros/src/agx_arm_description/agx_arm_urdf/piper/urdf/piper_with_gripper_description.xacro'


def fixture(tmp_path):
    frame, grasps, handeye, metadata = (tmp_path / n for n in ('frame.npz','grasps.npy','handeye.json','metadata.json'))
    xyz = np.zeros((10, 10, 3)); xyz[:,:,2] = .5
    np.savez(frame, xyz=xyz, color=np.zeros_like(xyz, dtype=np.uint8),
             mask=np.ones((10,10),bool), stamp=[42, 123])
    row = np.zeros((1,17)); row[0,:4] = [1., .04, .02, .03]
    row[0,4:13] = np.array([[0,0,1],[0,1,0],[-1,0,0]]).reshape(-1)
    row[0,13:16] = [0,0,.5]; np.save(grasps,row)
    handeye.write_text(json.dumps({'robot':'piper','mode':'real','base_frame':'base_link',
        'wrist_frame':'link6','camera_frame':'camera_depth_frame','quality_pass':True,
        'T_wrist_camera':np.eye(4).tolist()}))
    metadata.write_text(json.dumps({'source':'real_c1w_synchronized_capture','base_frame':'base_link',
        'wrist_frame':'link6','camera_frame':'camera_depth_frame','tf_method':'exact_timestamp',
        'sample_stamp':{'sec':42,'nanosec':123},'T_base_link6':np.eye(4).tolist(),
        'frame_sha256':hashlib.sha256(frame.read_bytes()).hexdigest(),
        'handeye_sha256':hashlib.sha256(handeye.read_bytes()).hexdigest()}))
    return frame, metadata, grasps, handeye


def test_real_transform_preview_and_hardware_gate(tmp_path):
    result = module.convert(*fixture(tmp_path), MODEL)
    assert result['frame'] == 'base_link'
    assert result['candidates'] and result['status'] == 'preview_only_not_executable'
    assert result['opening_profile']['max_total_opening_m'] is None
    assert not result['robot_commands_sent'] and not result['collision_checked']
    assert not result['reachability_checked']


@pytest.mark.parametrize('field,value', [('frame_sha256','bad'), ('tf_method','latest'),
                                          ('camera_frame','camera_color_frame')])
def test_rejects_mixed_or_unsynchronized_inputs(tmp_path, field, value):
    frame, metadata, grasps, handeye = fixture(tmp_path)
    data = json.loads(metadata.read_text()); data[field] = value
    metadata.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        module.convert(frame, metadata, grasps, handeye, MODEL)
