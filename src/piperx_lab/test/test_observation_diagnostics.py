#!/usr/bin/env python3
"""Offline synthetic tests for frame-level observation quality diagnostics.

Builds organized RGB-D frames (support plane + simple object patches) and
checks the sampling/coverage metrics and advisory suggestions of
``observation_diagnostics.compute_frame_diagnostics``. No ROS, no recorded
data, no truth poses.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[2]  # .../src
sys.path.insert(0, str(SRC / 'piperx_lab'))
from piperx_lab.observation_diagnostics import (  # noqa: E402
    compare_sampling,
    compute_frame_diagnostics,
    unique_voxel_count,
)

H, W = 120, 160
PIX_M = 0.001          # nominal 1 mm pixel footprint at the working distance
TABLE_Z = 0.50
NOISE = 0.0008


def base_scene(seed=0):
    """Full-frame support plane at TABLE_Z with millimetre noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:H, :W]
    xyz = np.zeros((H, W, 3), dtype=np.float32)
    xyz[..., 0] = (x - W / 2) * PIX_M
    xyz[..., 1] = (y - H / 2) * PIX_M
    xyz[..., 2] = TABLE_Z + rng.normal(0, NOISE, (H, W))
    return xyz


def add_tilted_object(xyz, rows, cols, z_center=0.46, tilt=0.0004, seed=1):
    """Overwrite a patch with a tilted surface (a box face seen at an angle)."""
    rng = np.random.default_rng(seed)
    r0, r1 = rows
    c0, c1 = cols
    rr, cc = np.mgrid[r0:r1, c0:c1]
    z = (z_center + tilt * (rr - (r0 + r1) / 2) + tilt * (cc - (c0 + c1) / 2) +
         rng.normal(0, NOISE, rr.shape))
    xyz[r0:r1, c0:c1, 2] = z
    mask = np.zeros((H, W), dtype=bool)
    mask[r0:r1, c0:c1] = True
    return mask


def tags(result):
    return [h.split(']')[0] + ']' for h in result['quality_hints']]


def test_normal_dense_frame_has_no_suggestions():
    xyz = base_scene()
    mask = add_tilted_object(xyz, (30, 90), (50, 110))
    result = compute_frame_diagnostics(xyz, mask)
    assert result['rejection_suggestions'] == {}
    assert result['frame']['valid_depth_ratio'] == pytest.approx(1.0)
    assert result['frame']['width'] == W and result['frame']['height'] == H
    target = result['target']
    assert target['points'] == int(mask.sum())
    assert target['unique_voxels'] >= 200
    assert target['duplicate_ratio'] < 0.95
    assert target['border_truncated'] is False
    assert target['depth_gap_count'] == 0
    assert target['depth_std_m'] > 0.004
    separation = result['target_table_separation']
    assert separation['separated'] is True
    assert separation['method'] == 'scene_z_histogram_peak'
    assert 0.02 < separation['gap_m'] < 0.08
    assert 0.03 < target['height_above_support_m'] < 0.08
    assert result['unique']['raw_points'] == H * W


def test_normal_frame_depth_histogram_is_normalized():
    xyz = base_scene()
    mask = add_tilted_object(xyz, (30, 90), (50, 110))
    result = compute_frame_diagnostics(xyz, mask)
    hist = result['target']['depth_histogram']
    assert len(hist) == 16
    assert sum(hist) == pytest.approx(1.0, abs=1e-6)
    assert min(hist) >= 0.0


def test_heavily_missing_depth_is_flagged():
    xyz = base_scene()
    mask = add_tilted_object(xyz, (30, 90), (50, 110))
    xyz[:, :120, 2] = 0  # invalidate everything left of the object patch
    result = compute_frame_diagnostics(xyz, mask)
    assert result['frame']['valid_depth_ratio'] < 0.7
    assert 'depth_heavily_missing' in result['rejection_suggestions']
    assert '[整图深度缺失]' in tags(result)


def test_duplicate_sampling_is_detected():
    xyz = base_scene()
    mask = add_tilted_object(xyz, (30, 90), (50, 110))  # only used for extent
    # Replace the whole patch with 50 exactly repeated surface points.
    coords = np.argwhere(mask)
    gx = (np.arange(50) % 10) * 0.006 - 0.027
    gy = (np.arange(50) // 10) * 0.006 - 0.027
    few = np.stack((gx, gy, np.full(50, 0.46)), axis=1).astype(np.float32)
    for i, (r, c) in enumerate(coords):
        xyz[r, c, :] = few[i % 50]
    result = compute_frame_diagnostics(xyz, mask)
    suggestions = result['rejection_suggestions']
    assert 'duplicate_dominant_sampling' in suggestions
    assert 'insufficient_unique_points' in suggestions
    target = result['target']
    assert target['unique_voxels'] == 50
    assert target['duplicate_ratio'] > 0.95
    assert target['exact_duplicate_ratio'] > 0.5
    assert target['points'] == len(coords)
    assert '[重复采样]' in tags(result)


def test_flat_single_surface_is_flagged():
    xyz = base_scene()
    r0, r1, c0, c1 = 10, 110, 30, 130
    xyz[r0:r1, c0:c1, 2] = 0.45 + np.random.default_rng(2).normal(
        0, 0.0003, (r1 - r0, c1 - c0))
    mask = np.zeros((H, W), dtype=bool)
    mask[r0:r1, c0:c1] = True
    result = compute_frame_diagnostics(xyz, mask)
    suggestions = result['rejection_suggestions']
    assert 'single_surface_only' in suggestions
    assert 'duplicate_dominant_sampling' not in suggestions
    assert 'depth_heavily_missing' not in suggestions
    target = result['target']
    assert target['depth_std_m'] <= 0.004
    assert target['coverage_bbox_fraction'] > 0.005
    assert result['target_table_separation']['separated'] is True


def test_mask_touching_image_border_is_flagged():
    xyz = base_scene()
    mask = add_tilted_object(xyz, (0, 60), (50, 110))
    result = compute_frame_diagnostics(xyz, mask)
    assert 'target_at_frame_border' in result['rejection_suggestions']
    assert result['target']['border_truncated'] is True
    assert result['target']['border_touch_fraction'] > 0.0
    assert '[边界截断]' in tags(result)


def test_target_and_table_depth_layers_mixed():
    xyz = base_scene()
    # Mask spans the object AND a ring of table around it.
    mask = np.zeros((H, W), dtype=bool)
    mask[0:120, 20:140] = True
    inner = add_tilted_object(xyz, (25, 95), (45, 115), z_center=0.44)
    result = compute_frame_diagnostics(xyz, mask)
    suggestions = result['rejection_suggestions']
    assert 'target_table_depth_mixed' in suggestions
    assert result['target']['depth_gap_count'] >= 1
    assert result['target_table_separation']['separated'] is False
    assert '[目标桌面混叠]' in tags(result)
    assert inner.sum() < mask.sum()


def test_compare_sampling_orders_information_content():
    xyz = base_scene()
    mask = add_tilted_object(xyz, (30, 90), (50, 110))
    result = compare_sampling(xyz, mask, sample_sizes=(2000, 5000, 20000))
    full = result['full']['unique_voxels']
    assert full > 0
    assert result['voxel_downsample']['points'] == full
    assert result['voxel_downsample']['coverage_fraction'] == pytest.approx(1.0)
    coverages = [entry['coverage_fraction'] for entry in result['random']]
    assert coverages == sorted(coverages)
    for entry in result['random']:
        assert entry['unique_voxels'] <= full
        assert entry['points'] == entry['sample_size']
    roi = result['roi_only']
    assert 0.0 < roi['coverage_fraction'] < 1.0
    assert roi['unique_voxels'] <= full


def test_invalid_inputs_raise_valueerror():
    with pytest.raises(ValueError, match='organized'):
        compute_frame_diagnostics(np.zeros((10, 10, 2)))
    with pytest.raises(ValueError, match='at least one pixel'):
        compute_frame_diagnostics(np.zeros((0, 10, 3)))
    xyz = base_scene()
    with pytest.raises(ValueError, match='mask must be'):
        compute_frame_diagnostics(xyz, np.zeros((H + 1, W), dtype=bool))
    with pytest.raises(ValueError, match='voxel_m'):
        unique_voxel_count(np.zeros((5, 3)), voxel_m=0.0)
    with pytest.raises(ValueError, match='mask must be'):
        compare_sampling(xyz, np.zeros((3, 3), dtype=bool))


def test_output_is_json_safe_and_handles_degenerate_frames():
    result = compute_frame_diagnostics(base_scene())
    assert result['target'] is None
    assert result['target_table_separation'] is None
    json.dumps(result)  # must not raise

    empty = np.zeros((H, W), dtype=bool)
    blank = np.zeros((H, W, 3), dtype=np.float32)  # no valid depth anywhere
    result = compute_frame_diagnostics(blank, empty)
    json.dumps(result)
    assert result['frame']['valid_depth_ratio'] == 0.0
    assert result['target']['points'] == 0
    assert 'insufficient_unique_points' in result['rejection_suggestions']
    assert 'depth_heavily_missing' in result['rejection_suggestions']
    assert result['target']['depth_median_m'] is None
    assert result['target']['depth_histogram'] == []
    assert result['target']['height_above_support_m'] is None
    assert result['target_table_separation']['separated'] is False
    assert result['target_table_separation']['method'] == 'unavailable'


def test_support_z_override_gives_height_above_support():
    xyz = base_scene()
    mask = add_tilted_object(xyz, (30, 90), (50, 110))
    result = compute_frame_diagnostics(xyz, mask, support_z=0.52)
    target_z = xyz[mask & (xyz[:, :, 2] > 0)][:, 2]
    assert result['target']['height_above_support_m'] == pytest.approx(
        0.52 - float(target_z.min()), abs=1e-6)
