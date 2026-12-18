"""Frame convention and traceable calibration/TCP configuration (P0-A).

Convention (project-wide): ``T_A_B`` maps a point expressed in frame B into
frame A, i.e. ``p_A = T_A_B @ p_B``. Inverses are written ``T_B_A``.

Frame inventory (all right-handed, metres, radians):

======================  =====================================================
frame                   description
======================  =====================================================
camera_optical          colour optical frame (X right, Y down, Z forward)
camera_depth            depth/SDK point-cloud optical frame (Z forward)
base_link               robot base (planning root)
link6                   wrist flange frame (joint 6 output)
tcp_link                MoveIt IK frame (flange in the current URDF)
gripper_contact         mid-point of the two fingertip contact pads
======================  =====================================================

A :class:`CalibrationRecord` bundles a hand-eye or TCP result with an
unoverwritable version tag, SHA-256, capture session id and the camera
serial it applies to. Consumers must pass the expected frame pair, camera
serial and minimum version; mismatches raise :class:`FrameContractError`
instead of being silently tolerated.
"""
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np

FRAME_CONVENTION = 'T_A_B maps B-frame coordinates into A (p_A = T_A_B @ p_B)'

KNOWN_FRAMES = {
    'camera_optical', 'camera_depth', 'base_link', 'link6', 'tcp_link',
    'gripper_contact',
}
UNIT = 'metres'
ANGLE_UNIT = 'radians'


class FrameContractError(ValueError):
    """Raised when a transform/calibration violates the frame contract."""


def validate_transform(matrix, frame_from, frame_to, *, name='T'):
    """Validate a 4x4 T_frame_from_frame_to under the project convention."""
    matrix = np.asarray(matrix, dtype=float)
    if frame_from not in KNOWN_FRAMES or frame_to not in KNOWN_FRAMES:
        raise FrameContractError(
            f'{name}: unknown frame(s) {frame_from!r}->{frame_to!r}; '
            f'known: {sorted(KNOWN_FRAMES)}')
    if frame_from == frame_to:
        raise FrameContractError(f'{name}: source and target frame identical')
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise FrameContractError(f'{name}: must be a finite 4x4 matrix')
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6):
        raise FrameContractError(f'{name}: bottom row must be [0,0,0,1]')
    rotation = matrix[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or
            not np.isclose(float(np.linalg.det(rotation)), 1.0, atol=1e-5)):
        raise FrameContractError(f'{name}: rotation must be orthonormal, det=+1')
    return matrix


def chain(*transforms):
    """Compose T_A_C = T_A_B @ T_B_C; every hop must chain frame names.

    The first hop's frame_from is the chain source, the last hop's frame_to
    the chain target, and every intermediate hop must land on the frame the
    next hop starts from -- a jumped chain raises instead of silently
    composing.
    """
    if not transforms:
        raise FrameContractError('chain: no transforms given')
    composed = None
    expected_from, expected_to = None, None
    for matrix, frame_from, frame_to in transforms:
        validate_transform(matrix, frame_from, frame_to)
        if composed is None:
            expected_from = frame_from
        elif frame_from != expected_to:
            raise FrameContractError(
                f'chain break: hop ends at {expected_to!r} but next starts '
                f'at {frame_from!r}')
        expected_to = frame_to
        composed = (np.asarray(matrix, dtype=float) if composed is None
                    else composed @ np.asarray(matrix, dtype=float))
    return composed


@dataclass
class CalibrationRecord:
    """A versioned, hashed calibration result (hand-eye or TCP offset)."""
    kind: str                       # 'handeye' | 'tcp_offset'
    T: list                         # 4x4
    frame_from: str
    frame_to: str
    version: int
    camera_serial: str
    session_id: str
    source_files: list = field(default_factory=list)
    notes: str = ''
    internal_consistency: str = 'unknown'   # pass | fail | unknown (own metric)
    independent_validation: str = 'pending' # pending | pass | fail (real robot)

    def digest(self) -> str:
        payload = json.dumps({
            'kind': self.kind, 'T': self.T, 'frame_from': self.frame_from,
            'frame_to': self.frame_to, 'version': self.version,
            'camera_serial': self.camera_serial, 'session_id': self.session_id,
            'source_files': self.source_files, 'notes': self.notes,
            'internal_consistency': self.internal_consistency,
            'independent_validation': self.independent_validation},
            sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self):
        return {'kind': self.kind, 'T': self.T, 'frame_from': self.frame_from,
                'frame_to': self.frame_to, 'version': self.version,
                'camera_serial': self.camera_serial, 'session_id': self.session_id,
                'source_files': self.source_files, 'notes': self.notes,
                'sha256': self.digest(),
                'internal_consistency': self.internal_consistency,
                'independent_validation': self.independent_validation,
                'convention': FRAME_CONVENTION, 'unit': UNIT}

    @classmethod
    def from_dict(cls, data):
        record = cls(
            kind=data['kind'], T=data['T'], frame_from=data['frame_from'],
            frame_to=data['frame_to'], version=int(data['version']),
            camera_serial=str(data['camera_serial']),
            session_id=str(data['session_id']),
            source_files=list(data.get('source_files', [])),
            notes=str(data.get('notes', '')),
            internal_consistency=str(data.get('internal_consistency', 'unknown')),
            independent_validation=str(data.get('independent_validation', 'pending')))
        expected = data.get('sha256')
        if expected and expected != record.digest():
            raise FrameContractError(
                f'calibration record sha256 mismatch: file says {expected}, '
                f'content hashes to {record.digest()}')
        return record

    def select(self, *, camera_serial, min_version=1, frame_from=None, frame_to=None):
        """Contract-checked selection: caller states what it requires."""
        if self.camera_serial != camera_serial:
            raise FrameContractError(
                f'calibration is for camera {self.camera_serial!r}, '
                f'requested {camera_serial!r}')
        if self.version < min_version:
            raise FrameContractError(
                f'calibration version {self.version} < required {min_version}')
        if self.internal_consistency != 'pass':
            raise FrameContractError(
                f'calibration internal consistency is '
                f'{self.internal_consistency!r}, not pass')
        if frame_from and self.frame_from != frame_from:
            raise FrameContractError(
                f'calibration maps {self.frame_from!r}->{self.frame_to!r}, '
                f'requested from {frame_from!r}')
        if frame_to and self.frame_to != frame_to:
            raise FrameContractError(
                f'calibration maps to {self.frame_to!r}, requested {frame_to!r}')
        return np.asarray(self.T, dtype=float)


def save_calibration_record(path, record: CalibrationRecord):
    """Write a calibration record; refuses to overwrite an existing one."""
    path = Path(path)
    if path.exists():
        raise FrameContractError(
            f'refusing to overwrite existing calibration record {path}; '
            'write a new version file instead')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record.to_dict(), indent=2) + '\n')


def load_calibration_record(path, *, camera_serial, min_version=1,
                            frame_from=None, frame_to=None):
    """Load and contract-check a calibration record from disk."""
    data = json.loads(Path(path).read_text())
    record = CalibrationRecord.from_dict(data)
    record.select(camera_serial=camera_serial, min_version=min_version,
                  frame_from=frame_from, frame_to=frame_to)
    return record


def numeric_example():
    """The documented end-to-end numeric example (contract reference).

    wrist→camera hand-eye and base→wrist joint FK compose into the camera
    pose in base; a synthetic camera-frame point maps through the full
    chain. Returns every intermediate so tests and the contract document
    can quote one consistent example.
    """
    def rot_z(angle):
        c, s = np.cos(angle), np.sin(angle)
        matrix = np.eye(4)
        matrix[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        return matrix

    T_base_link6 = rot_z(0.0).copy()
    T_base_link6[:3, 3] = [0.35, 0.0, 0.25]           # joint FK (synthetic)
    T_link6_camera = rot_z(np.pi).copy()
    T_link6_camera[:3, 3] = [0.02, 0.03, 0.06]        # hand-eye result
    T_base_camera = chain((T_base_link6, 'base_link', 'link6'),
                          (T_link6_camera, 'link6', 'camera_depth'))
    point_camera = np.array([0.0, 0.0, 0.30])         # object 30 cm in front
    point_base = (T_base_camera @ np.append(point_camera, 1.0))[:3]
    return {'T_base_link6': T_base_link6, 'T_link6_camera': T_link6_camera,
            'T_base_camera': T_base_camera, 'point_camera': point_camera,
            'point_base': point_base}
