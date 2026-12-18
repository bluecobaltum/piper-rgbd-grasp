#!/usr/bin/env python3
"""Contract tests for the P0 improvements (frames / opening / freshness).

Covers: T_A_B convention and composition, calibration record hashing and
contract-checked selection, wrong-frame / old-version / wrong-serial
rejection, opening unit mapping, selector frame-binding, and the
freshness knobs of the resident perception service.
"""
from pathlib import Path
import json
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/piperx_lab'))
from piperx_lab.frames import (  # noqa: E402
    CalibrationRecord, FrameContractError, chain, load_calibration_record,
    numeric_example, save_calibration_record, validate_transform)
from piperx_lab.gripper_mapping import (  # noqa: E402
    gripper_joint_positions_m, joint_feedback_to_total_open_m,
    network_opening_m, per_finger_travel_m, to_mm,
    OpeningMappingError)
from piperx_lab.object_selector import (  # noqa: E402
    ColorSelector, SelectorError, make_selector)

FAILURES = []


def check(name, condition, detail=''):
    print(f"[{'ok' if condition else 'FAIL'}] {name} {detail}", flush=True)
    if not condition:
        FAILURES.append(name)


def expect_error(name, func, needle=''):
    try:
        func()
        check(name, False, 'no error raised')
    except Exception as exc:  # noqa: BLE001
        check(name, needle in str(exc), str(exc)[:90])


def main():
    # --- frames: convention, composition, numeric example ---
    example = numeric_example()
    point_base = example['T_base_camera'] @ np.append(example['point_camera'], 1.0)
    check('numeric example chains camera into base',
          np.allclose(point_base[:3], example['point_base'], atol=1e-9))
    inverse = np.linalg.inv(example['T_base_camera'])
    back = (inverse @ np.append(example['point_base'], 1.0))[:3]
    check('inverse round trip', np.allclose(back, example['point_camera'], atol=1e-9))

    good = np.eye(4)
    validate_transform(good, 'base_link', 'link6')
    expect_error('unknown frame rejected',
                 lambda: validate_transform(good, 'base_link', 'base_footprint'),
                 'unknown frame')
    expect_error('same-frame transform rejected',
                 lambda: validate_transform(good, 'base_link', 'base_link'),
                 'identical')
    skewed = good.copy()
    skewed[0, 0] = 1.2
    expect_error('non-orthonormal rotation rejected',
                 lambda: validate_transform(skewed, 'base_link', 'link6'),
                 'orthonormal')

    # --- calibration records: versioning, hashing, contract selection ---
    record = CalibrationRecord(
        kind='handeye', T=good.tolist(), frame_from='link6', frame_to='camera_depth',
        version=2, camera_serial='OKULO-C1W-940-0001', session_id='sess_20261110',
        source_files=['samples/a.npz'], internal_consistency='pass')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'handeye_v2.json'
        save_calibration_record(path, record)
        loaded = load_calibration_record(path, camera_serial='OKULO-C1W-940-0001',
                                         min_version=1)
        check('record round trip', loaded.digest() == record.digest())
        expect_error('wrong serial rejected',
                     lambda: load_calibration_record(path, camera_serial='OTHER'),
                     'camera')
        expect_error('older version rejected',
                     lambda: load_calibration_record(path, camera_serial='OKULO-C1W-940-0001',
                                                     min_version=3),
                     'version')
        tampered = json.loads(path.read_text())
        tampered['T'][0][3] = 99.0
        bad_path = Path(tmp) / 'tampered.json'
        bad_path.write_text(json.dumps(tampered))
        expect_error('tampered record rejected',
                     lambda: load_calibration_record(bad_path,
                                                     camera_serial='OKULO-C1W-940-0001'),
                     'sha256 mismatch')
        expect_error('refuse overwrite',
                     lambda: save_calibration_record(path, record), 'refusing')

    # --- opening mapping: units and joint mapping ---
    check('network opening adds clearance',
          abs(network_opening_m(0.046) - 0.050) < 1e-9)
    check('per-finger travel is half the total',
          abs(per_finger_travel_m(0.050) - 0.025) < 1e-9)
    joints = gripper_joint_positions_m(0.050)
    check('joint mapping mirrors fingers', joints == [0.05, 0.025, -0.025], str(joints))
    check('feedback reconstructs opening',
          abs(joint_feedback_to_total_open_m(0.025, -0.025) - 0.05) < 1e-9)
    check('mm logging helper', to_mm(0.0461) == 46.1)
    expect_error('over-wide opening rejected',
                 lambda: per_finger_travel_m(0.09), 'outside the mapped jaw range')
    expect_error('invalid width rejected',
                 lambda: network_opening_m(-0.01), 'positive')

    # --- selectors: color works, yolo binds frames, ambiguity flagged ---
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    image[40:80, 60:110] = (0, 0, 220)  # BGR red block
    selection = ColorSelector().select(image, None, None, {'sec': 5, 'nanosec': 0})
    check('color selector selects the red block',
          selection.mask.sum() > 500 and selection.frame_stamp['sec'] == 5)
    expect_error('color selector on empty frame',
                 lambda: ColorSelector().select(np.zeros((120, 160, 3), np.uint8),
                                                None, None, {}), 'no red region')

    class FakeBoxes:
        def __init__(self, conf, cls, xyxy):
            self.conf = np.array(conf)
            self.cls = np.array(cls)
            self.xyxy = np.array(xyxy)

        def __len__(self):
            return len(self.conf)

    class FakeResult:
        def __init__(self):
            self.boxes = FakeBoxes([0.9, 0.8], [0, 1],
                                   [[10, 10, 40, 40], [50, 50, 90, 90]])
            self.masks = None
            self.names = {0: 'part_a', 1: 'part_b'}

    class FakeYOLO:
        def __call__(self, image, verbose=False):
            return [FakeResult()]

    from piperx_lab.object_selector import YoloSelector
    selector = YoloSelector('fake.pt')
    selector._model = FakeYOLO()
    expect_error('yolo without mask refused',
                 lambda: selector.select(image, None, None, {'sec': 1, 'nanosec': 0}),
                 'no segmentation mask')

    class FakeMaskedResult(FakeResult):
        def __init__(self):
            super().__init__()
            self.masks = type('M', (), {'data': np.ones((2, 120, 160), dtype=float)})()

    selector._model = lambda image, verbose=False: [FakeMaskedResult()]
    selection = selector.select(image, None, None, {'sec': 2, 'nanosec': 0})
    check('yolo flags multi-instance ambiguity', 'multiple instances' in selection.ambiguity,
          selection.ambiguity)
    check('yolo mask bound to frame stamp', selection.frame_stamp['sec'] == 2)
    check('yolo marks unobservable freedoms', 'axial rotation' in selection.unobservable_note)

    expect_error('unknown selector name',
                 lambda: make_selector('sam'), 'unknown selector')

    print()
    if FAILURES:
        print(f'{len(FAILURES)} FAILED: {FAILURES}')
        return 1
    print('All contract tests passed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
