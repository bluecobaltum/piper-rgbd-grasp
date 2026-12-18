"""Frame-level observation quality diagnostics for organized RGB-D clouds.

Complements the geometry-only quality checks in ``object_observation.py``
(mask overlap, inlier fraction, hull ratios) with whole-frame and target-level
sampling/coverage metrics:

- whole-frame valid depth ratio (how much of the image actually carries depth),
- unique 2.5 mm voxel counts vs raw point counts (did repeated sampling add
  points without adding surface information?),
- target mask coverage of the image, border truncation, depth spread,
  depth histogram holes (occlusion / layering proxy) and height above support,
- a target-vs-dominant-scene-layer depth separation proxy,
- human-readable hints (Chinese) and advisory rejection suggestions.

Everything is advisory: the suggestions here are NOT hard rejections and are
never fed back into feasibility decisions. Deliberately no point-cloud rank /
mathematical-degeneracy gating: a sparse or planar cloud is reported as such,
and the caller decides what to do.

No ROS imports, no truth input: the only inputs are the organized camera-frame
cloud ``xyz`` (HxWx3, z along the optical axis) and an optional HxW target
mask, so the module runs offline on saved frames.

Threshold defaults and rationale (all measurable, calibrated on
records/graspnet_gazebo and records/real_grasp_20261110):

- ``voxel_m = 0.0025``: matches ``observation_fusion.VOXEL_M``; 2.5 mm is fine
  enough to separate graspable-object surfaces while deduplicating sensor noise.
- ``min_unique_voxels = 200``: below ~200 distinct 2.5 mm cells the visible
  surface carries less information than the minimum cluster (200 raw points)
  that ``build_generic_observation`` already requires; 8 % of saved frames fall
  under this and deserve the flag.
- ``duplicate_voxel_ratio = 0.95``: normal pixel sampling on an object surface
  already yields 0.5-0.8 voxel-level redundancy (measured), so only near-total
  voxel saturation (>95 %) is flagged from voxels alone.
- ``duplicate_exact_ratio = 0.5``: bit-identical repeated rows never occur in
  healthy sensor data (measured max 0.0); any large exact-duplicate fraction
  means a frozen stream or a duplicated sampler, so 0.5 is generous.
- ``min_valid_depth_ratio = 0.7``: sim frames are at 1.0 and healthy real
  frames around 0.55-0.8; below 0.7 the scene model is missing large parts of
  the workspace.
- ``flat_depth_std_m = 0.004`` / ``flat_min_bbox_fraction = 0.005``: sensor
  noise stays around 1-2 mm and a 2.5 mm voxel adds ~1.5 mm quantization, so a
  target with <=4 mm depth std over a large footprint (>=0.5 % of the image)
  is a face-on plane or a single curved side, not a graspable 3-D surface.
- ``scene_z_bin_m = 0.005``: same bin as ``estimate_table_height`` in
  ``object_observation.py``.
- ``table_peak_min_fraction = 0.02``: a uniform depth spread over a 0.3 m
  scene span puts ~1.9 % of points in each 5 mm bin; a layer must beat that
  floor to be called a layer. Oblique tables peak at 2-5 %, top-down tables
  far above.
- ``table_sep_min_gap_m = 0.008``: below 8 mm the target and the dominant
  layer are inside the voxel + noise band and depth alone cannot separate them.
- ``support_layer_min_fraction = 0.08`` and ``support_plane_max_residual_m =
  0.008``: height above support is only estimated when a genuinely dominant
  far layer exists (>=8 % of scene points in one 5 mm band, local MAD <=8 mm),
  mirroring ``estimate_table_height``'s strength/residual gates. Oblique views
  (the common case in the records) correctly yield no support estimate.
- ``support_max_span_m = 0.25``: matches ``max_height_m`` in
  ``build_generic_observation``; a far layer beyond 25 cm from the target is
  background, not the surface under the object.
- ``gap_empty_fraction = 0.01``: a histogram bin holding <1 % of target points
  is a hole, not quantization noise.
- ``mixed_secondary_fraction = 0.2`` / ``mixed_min_spread_m = 0.03``: a mask
  straddling target and table shows two depth bands split by a >=8 mm hole,
  each band holding >=20 % of points, over >=30 mm total spread.
- ``border_px = 8``: a ~8 px band is enough to catch masks clipped by the
  image edge while ignoring near-edge noise.
"""
import numpy as np

VOXEL_M = 0.0025  # 2.5 mm, same grid as observation_fusion.VOXEL_M

__all__ = ['compute_frame_diagnostics', 'compare_sampling', 'unique_voxel_count']


def unique_voxel_count(points, voxel_m=VOXEL_M):
    """Number of distinct voxel cells occupied by an Nx3 point cloud.

    Uses the same rounding rule as ``observation_fusion._voxel_keys`` so the
    counts are comparable with multi-view fusion statistics.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.size == 0:
        return 0
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('unique_voxel_count expects an Nx3 point cloud')
    if not np.isfinite(voxel_m) or voxel_m <= 0:
        raise ValueError(f'voxel_m must be positive, got {voxel_m}')
    keys = np.round(points / voxel_m).astype(np.int64)
    return int(np.unique(keys, axis=0).shape[0])


def _exact_duplicate_ratio(points):
    """Fraction of rows that duplicate an earlier row bit-for-bit.

    Healthy sensor clouds have ~0 (every pixel resolves slightly different
    coordinates); a frozen stream or an over-eager sampler repeats whole
    points, which no voxel grid can rescue.
    """
    if len(points) == 0:
        return 0.0
    rows = np.ascontiguousarray(points, dtype=np.float64)
    view = rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1])))
    return float(1.0 - np.unique(view).size / len(rows))


def _organized_valid(xyz):
    """Validate the organized cloud and return its valid-pixel mask (H, W).

    A pixel is valid when all three coordinates are finite and z > 0
    (z is the optical-axis depth; 0 is the conventional "no return").
    """
    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError(
            f'xyz must be an organized HxWx3 point cloud, got shape {points.shape}')
    if points.shape[0] == 0 or points.shape[1] == 0:
        raise ValueError('xyz must have at least one pixel')
    return np.isfinite(points).all(axis=2) & (points[:, :, 2] > 0)


def _layer_from_histogram(z_values, bin_m, all_count, band_bins=2):
    """Dominant z layer of a 1-D depth sample: (layer_z, strength, residual).

    The layer is the modal ``bin_m`` bin, refined to the median of points
    within ``band_bins`` bins of the peak. ``strength`` is the peak-bin share
    of ``all_count`` (the full scene, not just the histogrammed window) and
    ``residual`` the median absolute deviation inside that band, a planarity
    proxy. Returns (None, 0.0, None) for empty input.
    """
    if len(z_values) == 0 or all_count <= 0:
        return None, 0.0, None
    z_min, z_max = float(z_values.min()), float(z_values.max())
    if z_max - z_min < bin_m:
        return float(np.median(z_values)), float(len(z_values) / all_count), \
            float(np.median(np.abs(z_values - np.median(z_values))))
    edges = np.arange(z_min, z_max + bin_m, bin_m)
    hist, _ = np.histogram(z_values, bins=edges)
    peak = int(hist.argmax())
    lo, hi = max(0, peak - band_bins), min(len(edges) - 1, peak + band_bins + 1)
    near = z_values[(z_values >= edges[lo]) & (z_values < edges[hi])]
    layer_z = float(np.median(near)) if len(near) else \
        float((edges[peak] + edges[peak + 1]) / 2)
    strength = float(hist[peak] / all_count)
    residual = float(np.median(np.abs(near - layer_z))) if len(near) else None
    return layer_z, strength, residual


def _depth_histogram(depth, bins):
    """Normalized histogram of target depths over their own range."""
    if len(depth) == 0 or bins <= 0:
        return []
    span = float(depth.max() - depth.min())
    if span < 1e-9:
        return [1.0]
    hist, _ = np.histogram(depth, bins=bins, range=(depth.min(), depth.max()))
    total = hist.sum()
    return [float(c / total) for c in hist]


def _gap_and_secondary_layer(hist_norm, bin_span_m, empty_fraction,
                             min_gap_m, secondary_fraction):
    """Interior histogram holes and whether they split two real depth bands.

    Returns (gap_count, split_flag). A hole is a run of consecutive interior
    bins below ``empty_fraction`` between occupied bins. ``split_flag`` marks a
    hole wide enough (>= min_gap_m) that both sides hold >= secondary_fraction
    of the mass: the mask spans two distinct depth layers (target + table, or
    object + occluder). The overall-spread gate is applied by the caller.
    """
    occupied = [i for i, v in enumerate(hist_norm) if v >= empty_fraction]
    if len(occupied) < 2:
        return 0, False
    first, last = occupied[0], occupied[-1]
    gaps = []
    run_start = None
    for i in range(first, last + 1):
        if hist_norm[i] < empty_fraction:
            if run_start is None:
                run_start = i
        elif run_start is not None:
            gaps.append((run_start, i - run_start))
            run_start = None
    split = False
    for start, width in gaps:
        if width * bin_span_m < min_gap_m:
            continue
        left = sum(hist_norm[:start])
        right = 1.0 - left - sum(hist_norm[start:start + width])
        if min(left, right) >= secondary_fraction:
            split = True
            break
    return len(gaps), split


def _target_depth_block(depth, points_count, params):
    """Depth statistics, histogram, gap count and bimodal split for a target."""
    depth = np.asarray(depth, dtype=np.float64)
    block = {
        'depth_median_m': float(np.median(depth)) if len(depth) else None,
        'depth_std_m': float(depth.std()) if len(depth) else None,
        'depth_p10_p90_m': float(np.percentile(depth, 90) - np.percentile(depth, 10))
        if len(depth) else None,
        'depth_min_m': float(depth.min()) if len(depth) else None,
        'depth_max_m': float(depth.max()) if len(depth) else None,
        'depth_histogram': [],
        'depth_gap_count': 0,
    }
    if not len(depth):
        return block, False
    block['depth_histogram'] = _depth_histogram(depth, params['depth_bins'])
    span = max(block['depth_max_m'] - block['depth_min_m'], 1e-9)
    if len(block['depth_histogram']) > 1:
        bin_span_m = span / len(block['depth_histogram'])
        gaps, split = _gap_and_secondary_layer(
            block['depth_histogram'], bin_span_m, params['gap_empty_fraction'],
            params['table_sep_min_gap_m'], params['mixed_secondary_fraction'])
        block['depth_gap_count'] = gaps
        spread = block['depth_p10_p90_m'] or 0.0
        split = split and spread >= params['mixed_min_spread_m']
        return block, split
    return block, False


def compute_frame_diagnostics(xyz, mask=None, *, voxel_m=VOXEL_M,
                              border_px=8, depth_bins=16, support_z=None,
                              min_unique_voxels=200,
                              duplicate_voxel_ratio=0.95,
                              duplicate_exact_ratio=0.5,
                              min_valid_depth_ratio=0.7,
                              flat_depth_std_m=0.004,
                              flat_min_bbox_fraction=0.005,
                              scene_z_bin_m=0.005,
                              table_peak_min_fraction=0.02,
                              table_sep_min_gap_m=0.008,
                              support_layer_min_fraction=0.08,
                              support_plane_max_residual_m=0.008,
                              support_max_span_m=0.25,
                              gap_empty_fraction=0.01,
                              mixed_secondary_fraction=0.2,
                              mixed_min_spread_m=0.03):
    """Whole-frame and target-level sampling/coverage diagnostics.

    ``xyz`` is an organized HxWx3 camera-frame cloud (z along the optical
    axis), ``mask`` an optional HxW bool target mask, ``support_z`` an optional
    caller-supplied support-plane depth in the same camera frame (e.g. from a
    prior ``estimate_table_height`` call) used for ``height_above_support_m``.

    Returns a JSON-safe dict with ``frame``, ``unique``, ``target`` (None
    without mask), ``target_table_separation``, ``quality_hints`` (Chinese,
    tagged with ``[tag]`` for histogramming) and ``rejection_suggestions``
    (advisory only, never a feasibility verdict, never a rank check).
    """
    params = {'depth_bins': int(depth_bins), 'gap_empty_fraction': gap_empty_fraction,
              'table_sep_min_gap_m': table_sep_min_gap_m,
              'mixed_secondary_fraction': mixed_secondary_fraction,
              'mixed_min_spread_m': mixed_min_spread_m}
    valid = _organized_valid(xyz)
    height, width = valid.shape
    valid_points = xyz[valid]
    frame_valid_count = int(valid.sum())
    hints = []
    suggestions = {}

    frame_block = {
        'width': int(width), 'height': int(height),
        'valid_pixels': frame_valid_count,
        'valid_depth_ratio': float(frame_valid_count / valid.size),
    }
    if frame_block['valid_depth_ratio'] < min_valid_depth_ratio:
        suggestions['depth_heavily_missing'] = (
            f"整图有效深度比例仅 {frame_block['valid_depth_ratio']:.0%}"
            f"（阈值 {min_valid_depth_ratio:.0%}），场景深度大范围缺失")
        hints.append(
            f"[整图深度缺失] 整图有效深度比例仅 {frame_block['valid_depth_ratio']:.0%}，"
            "深度数据大范围缺失，场景重建不完整")

    def sampling_block(points):
        raw = int(len(points))
        voxels = unique_voxel_count(points, voxel_m)
        exact_ratio = _exact_duplicate_ratio(points) if raw else 0.0
        return {
            'raw_points': raw,
            'unique_voxels': voxels,
            'duplicate_ratio': float(1.0 - voxels / raw) if raw else 0.0,
            'exact_unique_points': int(round(raw * (1.0 - exact_ratio))),
            'exact_duplicate_ratio': float(exact_ratio),
        }

    def sampling_warnings(block, what):
        if block['raw_points'] == 0:
            return
        if block['exact_duplicate_ratio'] >= duplicate_exact_ratio or (
                block['duplicate_ratio'] >= duplicate_voxel_ratio and
                block['unique_voxels'] < min_unique_voxels):
            suggestions['duplicate_dominant_sampling'] = (
                f"{what}原始点 {block['raw_points']} 个中唯一体素仅 "
                f"{block['unique_voxels']} 个，完全重复点占比 "
                f"{block['exact_duplicate_ratio']:.0%}，重复采样未增加表面信息")
            hints.append(
                f"[重复采样] {what}唯一体素仅 {block['unique_voxels']} 个"
                f"（原始点 {block['raw_points']}），重复采样贡献 "
                f"{block['duplicate_ratio']:.0%}，未带来新表面信息")

    unique_block = sampling_block(valid_points)
    sampling_warnings(unique_block, '整帧点云')

    if mask is None:
        return {'frame': frame_block, 'unique': unique_block, 'target': None,
                'target_table_separation': None, 'quality_hints': hints,
                'rejection_suggestions': suggestions}

    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.shape != (height, width):
        raise ValueError(
            f'mask must be HxW bool with shape {(height, width)}, got {mask.shape}')
    mask = mask.astype(bool)
    mask_pixels = int(mask.sum())
    target_valid = mask & valid
    target_points = xyz[target_valid]
    target_block = {
        'mask_pixels': mask_pixels,
        'points': int(len(target_points)),
    }
    if mask_pixels:
        rows = np.where(mask.any(axis=1))[0]
        cols = np.where(mask.any(axis=0))[0]
        bbox_fraction = ((rows[-1] - rows[0] + 1) * (cols[-1] - cols[0] + 1)) / mask.size
        border_band = np.zeros((height, width), dtype=bool)
        border_band[:border_px, :] = True
        border_band[-border_px:, :] = True
        border_band[:, :border_px] = True
        border_band[:, -border_px:] = True
        border_touch_fraction = float((mask & border_band).sum() / mask_pixels)
        target_block.update({
            'coverage_bbox_fraction': float(bbox_fraction),
            'bbox_rows': [int(rows[0]), int(rows[-1])],
            'bbox_cols': [int(cols[0]), int(cols[-1])],
            'border_truncated': bool(border_touch_fraction > 0.0),
            'border_touch_fraction': border_touch_fraction,
        })
        if border_touch_fraction > 0.0:
            suggestions['target_at_frame_border'] = (
                f"目标掩码有 {border_touch_fraction:.0%} 像素落在图像边缘 "
                f"{border_px}px 带内，目标可能被图像边界截断")
            hints.append(
                f"[边界截断] 目标掩码触及图像边界（边缘 {border_px}px 带内占比 "
                f"{border_touch_fraction:.0%}），目标可能被截断")
    else:
        target_block.update({
            'coverage_bbox_fraction': 0.0, 'bbox_rows': None, 'bbox_cols': None,
            'border_truncated': False, 'border_touch_fraction': 0.0,
        })

    target_block.update(sampling_block(target_points))
    if target_block['points'] == 0:
        suggestions['insufficient_unique_points'] = (
            '目标掩码内没有有效深度点，无法构成表面观测')
        hints.append('[唯一体素不足] 目标掩码内没有有效深度点')
        target_block.update({
            'depth_median_m': None, 'depth_std_m': None, 'depth_p10_p90_m': None,
            'depth_min_m': None, 'depth_max_m': None, 'depth_histogram': [],
            'depth_gap_count': 0,
        })
    else:
        if target_block['unique_voxels'] < min_unique_voxels:
            suggestions['insufficient_unique_points'] = (
                f"目标唯一体素仅 {target_block['unique_voxels']} 个"
                f"（阈值 {min_unique_voxels}），表面信息量偏低")
            hints.append(
                f"[唯一体素不足] 目标唯一体素仅 {target_block['unique_voxels']} 个"
                f"（原始点 {target_block['points']}），表面信息量偏低")
        sampling_warnings(target_block, '目标点云')
        depth = target_points[:, 2]
        depth_block, bimodal_split = _target_depth_block(depth, len(depth), params)
        target_block.update(depth_block)
        if (target_block['depth_std_m'] is not None and
                target_block['depth_std_m'] <= flat_depth_std_m and
                bbox_fraction >= flat_min_bbox_fraction):
            suggestions['single_surface_only'] = (
                f"目标深度 std 仅 {target_block['depth_std_m'] * 1e3:.1f} mm 且 "
                f"bbox 覆盖 {bbox_fraction:.1%} 图像面积，近似平面/单侧曲面")
            hints.append(
                f"[单层曲面] 目标深度 std 仅 {target_block['depth_std_m'] * 1e3:.1f} mm"
                f" 且 bbox 覆盖 {bbox_fraction:.1%}，近似平面或单侧曲面")
        if target_block['depth_gap_count'] > 0:
            hints.append(
                f"[深度空洞] 目标深度直方图发现 {target_block['depth_gap_count']} 处"
                "明显空洞，可能存在遮挡或断层")
        if bimodal_split:
            suggestions['target_table_depth_mixed'] = (
                '目标掩码内出现两个被空洞隔开的深度层，掩码可能同时覆盖目标与桌面')
            hints.append(
                '[目标桌面混叠] 目标掩码内深度呈双层分布（中间存在空洞），'
                '可能同时覆盖目标与桌面/其他物体')

    # Target vs dominant scene layer separation (proxy along camera z).
    separation = {'separated': False, 'gap_m': None, 'method': 'unavailable',
                  'layer_z': None, 'layer_strength': None, 'reason': None}
    if mask_pixels and target_block['points']:
        scene = xyz[valid & ~mask]
        scene_z = scene[:, 2]
        target_median = float(np.median(target_points[:, 2]))
        layer_z, strength, _ = _layer_from_histogram(
            scene_z, scene_z_bin_m, frame_valid_count)
        separation['layer_z'] = layer_z
        separation['layer_strength'] = strength
        if layer_z is None or strength < table_peak_min_fraction:
            separation['reason'] = 'no_dominant_scene_layer'
            hints.append(
                '[目标桌面混叠] 场景深度直方图无明显主导层，无法估计目标-桌面分离度')
        elif abs(layer_z - target_median) <= table_sep_min_gap_m:
            separation['reason'] = 'dominant_layer_coincides_with_target'
            if 'target_table_depth_mixed' not in suggestions:
                suggestions['target_table_depth_mixed'] = (
                    f"场景主导层深度 {layer_z:.3f} m 与目标中位深度 "
                    f"{target_median:.3f} m 重叠（间隔 {abs(layer_z - target_median) * 1e3:.1f} mm），"
                    "深度维度上无法区分目标与桌面")
                hints.append(
                    '[目标桌面混叠] 场景主导层与目标深度重叠'
                    f"（间隔 {abs(layer_z - target_median) * 1e3:.1f} mm），"
                    "深度维度难以分离目标与桌面")
        else:
            separation.update({
                'separated': True, 'gap_m': float(abs(layer_z - target_median)),
                'method': 'scene_z_histogram_peak', 'reason': None,
            })
            hints.append(
                f"[目标-桌面间隔] 目标与场景主导层深度间隔约 "
                f"{abs(layer_z - target_median) * 1e3:.0f} mm（层强度 {strength:.0%}）")
    elif target_block['points'] == 0:
        separation['reason'] = 'no_valid_target_points'
    else:
        separation['reason'] = 'insufficient_scene_points'
    target_block['height_above_support_m'] = None
    if target_block['points'] and support_z is not None:
        target_block['height_above_support_m'] = float(
            abs(float(support_z) - float(np.min(target_points[:, 2]))))
    elif target_block['points']:
        # Estimate the support as a dominant, locally planar scene layer beyond
        # the target's far surface (for a top-down wrist camera: the table).
        beyond = xyz[valid & ~mask]
        beyond = beyond[beyond[:, 2] >= float(np.max(target_points[:, 2])) +
                        table_sep_min_gap_m]
        if len(beyond) >= 200:
            layer_z, strength, residual = _layer_from_histogram(
                beyond[:, 2], scene_z_bin_m, frame_valid_count)
            if (layer_z is not None and strength >= support_layer_min_fraction and
                    residual is not None and residual <= support_plane_max_residual_m and
                    layer_z - float(np.max(target_points[:, 2])) <= support_max_span_m):
                target_block['height_above_support_m'] = float(
                    layer_z - float(np.min(target_points[:, 2])))
                hints.append(
                    f"[目标-桌面间隔] 估计目标高出支撑面约 "
                    f"{target_block['height_above_support_m'] * 1e3:.0f} mm"
                    "（远端主导平面层）")

    return {'frame': frame_block, 'unique': unique_block, 'target': target_block,
            'target_table_separation': separation, 'quality_hints': hints,
            'rejection_suggestions': suggestions}


def compare_sampling(xyz, mask=None, sample_sizes=(2000, 5000, 20000),
                     voxel_m=VOXEL_M, seed=0):
    """Compare information content of random / voxel / ROI-only sampling.

    Random subsampling of the valid pixels is compared against full voxel
    deduplication (the information ceiling: one point per 2.5 mm cell) and
    ROI-only (mask) sampling. ``coverage_fraction`` is the share of the full
    cloud's unique voxels each strategy retains, i.e. how much surface
    information survives downsampling. Deterministic via ``seed``.
    """
    valid = _organized_valid(xyz)
    points = np.asarray(xyz, dtype=np.float64)[valid]
    full_unique = unique_voxel_count(points, voxel_m)
    result = {
        'full': {'points': int(len(points)), 'unique_voxels': int(full_unique)},
        'random': [],
    }
    rng = np.random.default_rng(seed)
    for size in sample_sizes:
        size = int(min(size, len(points)))
        if size <= 0:
            continue
        idx = rng.choice(len(points), size=size, replace=False)
        sampled = points[idx]
        sampled_unique = unique_voxel_count(sampled, voxel_m)
        result['random'].append({
            'sample_size': int(size),
            'points': int(len(sampled)),
            'unique_voxels': int(sampled_unique),
            'coverage_fraction': float(sampled_unique / full_unique) if full_unique else 0.0,
        })
    # Voxel downsampling keeps one point per occupied cell: the ceiling.
    voxel_keys = np.round(points / voxel_m).astype(np.int64)
    _, first = np.unique(voxel_keys, axis=0, return_index=True)
    result['voxel_downsample'] = {
        'points': int(len(first)),
        'unique_voxels': int(full_unique),
        'coverage_fraction': 1.0 if full_unique else 0.0,
    }
    if mask is not None:
        mask = np.asarray(mask)
        if mask.ndim != 2 or mask.shape != valid.shape:
            raise ValueError(f'mask must be HxW bool with shape {valid.shape}')
        roi_points = points[np.asarray(mask, dtype=bool)[valid]]
        roi_unique = unique_voxel_count(roi_points, voxel_m)
        result['roi_only'] = {
            'points': int(len(roi_points)),
            'unique_voxels': int(roi_unique),
            'coverage_fraction': float(roi_unique / full_unique) if full_unique else 0.0,
        }
    return result
