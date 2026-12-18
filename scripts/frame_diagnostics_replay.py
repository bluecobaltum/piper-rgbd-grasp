#!/usr/bin/env python3
"""Offline replay of frame-level observation quality diagnostics.

Reads every saved ``frame.npz`` under ``--records-root`` (recursively) plus any
``--extra-glob`` patterns (e.g. real-robot frames), runs
``piperx_lab.observation_diagnostics.compute_frame_diagnostics`` on each, and
writes per-frame JSONL records plus a summary JSON:

- hint / rejection-suggestion histograms (by ``[tag]`` and by key),
- per-source group statistics (``simulation`` vs ``real``, inferred from the
  path only -- never from summary.json or any truth file),
- a padded-bbox x depth-window grid recomputing GraspNet-style input stats
  (point count, unique voxel count, valid rate) for each ROI padding and
  depth tolerance combination,
- random-vs-voxel-vs-ROI sampling comparison aggregates.

Only ``xyz`` / ``mask`` arrays of the frames are read. Simulation truth files
(summary.json, spawn poses) are never opened: the diagnostics are truth-free
by construction. Corrupted frames are counted as errors and skipped.
"""
from pathlib import Path
import argparse
import glob
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT / 'src' / 'piperx_lab'))
from piperx_lab.observation_diagnostics import (  # noqa: E402
    compare_sampling,
    compute_frame_diagnostics,
    unique_voxel_count,
)


def infer_source(path):
    """Group frames by path keyword only ('real' vs everything else)."""
    return 'real' if 'real' in str(path).lower() else 'simulation'


def find_frames(records_root, extra_globs):
    """Collect frame.npz paths from the records root and extra globs."""
    paths = []
    root = Path(records_root)
    if root.is_dir():
        paths.extend(sorted(root.rglob('frame.npz')))
    for pattern in extra_globs or []:
        paths.extend(sorted(glob.glob(str(pattern))))
    seen = set()
    unique = []
    for path in paths:
        resolved = str(Path(path).resolve())
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def load_frame(path):
    """Read xyz and mask from a saved frame; returns (xyz, mask_or_None)."""
    with np.load(path, allow_pickle=False) as data:
        if 'xyz' not in data.files:
            raise KeyError('missing xyz key')
        xyz = np.asarray(data['xyz'], dtype=np.float32)
        mask = np.asarray(data['mask'], dtype=bool) if 'mask' in data.files else None
    if xyz.ndim != 3 or xyz.shape[2] != 3:
        raise ValueError(f'xyz has shape {xyz.shape}, expected HxWx3')
    if mask is not None and mask.shape != xyz.shape[:2]:
        raise ValueError(f'mask shape {mask.shape} does not match xyz {xyz.shape[:2]}')
    return xyz, mask


def roi_depth_window_grid(xyz, mask, valid, paddings, windows, voxel_m):
    """GraspNet-input statistics for each ROI padding x depth window combo.

    The ROI is the mask pixel bbox padded by ``paddings`` pixels; the depth
    window keeps points within +/-``windows`` metres of the median target
    depth (the same window shape depth_selection.py applies around a seed).
    """
    target_valid = mask & valid
    if not target_valid.any():
        return []
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    z_ref = float(np.median(xyz[target_valid][:, 2]))
    height, width = mask.shape
    grid = []
    for pad in paddings:
        r0, r1 = max(0, rows[0] - pad), min(height - 1, rows[-1] + pad)
        c0, c1 = max(0, cols[0] - pad), min(width - 1, cols[-1] + pad)
        sub_valid = valid[r0:r1 + 1, c0:c1 + 1]
        sub_points = xyz[r0:r1 + 1, c0:c1 + 1][sub_valid]
        for window in windows:
            in_window = np.abs(sub_points[:, 2] - z_ref) <= window
            window_points = sub_points[in_window]
            grid.append({
                'roi_padding_px': int(pad),
                'depth_window_m': float(window),
                'bbox_rows': [int(r0), int(r1)],
                'bbox_cols': [int(c0), int(c1)],
                'bbox_pixels': int(sub_valid.size),
                'bbox_valid_points': int(len(sub_points)),
                'valid_ratio_in_bbox': float(len(sub_points) / sub_valid.size),
                'in_window_points': int(len(window_points)),
                'in_window_unique_voxels': unique_voxel_count(window_points, voxel_m),
                'window_fraction': float(len(window_points) / len(sub_points))
                if len(sub_points) else None,
            })
    return grid


def hint_tag(hint):
    """Histogram bucket for a hint: its leading [tag]."""
    return hint.split(']')[0] + ']' if hint.startswith('[') else hint


def add_to_histogram(hist, keys):
    for key in keys:
        hist[key] = hist.get(key, 0) + 1


def mean_or_none(values):
    values = [v for v in values if v is not None]
    return float(sum(values) / len(values)) if values else None


def aggregate(records):
    """Group-level statistics shared by the summary and per-source blocks."""
    agg = {
        'frames': len(records),
        'frames_with_mask': sum(1 for r in records if r.get('frames_with_mask')),
        'hint_histogram': defaultdict(int),
        'rejection_suggestion_histogram': defaultdict(int),
        'separation_histogram': defaultdict(int),
        'mean_valid_depth_ratio': mean_or_none(
            [r['diagnostics']['frame']['valid_depth_ratio'] for r in records]),
        'mean_target_points': mean_or_none(
            [r['diagnostics']['target']['points'] for r in records
             if r.get('frames_with_mask')]),
        'mean_target_unique_voxels': mean_or_none(
            [r['diagnostics']['target']['unique_voxels'] for r in records
             if r.get('frames_with_mask')]),
        'mean_target_duplicate_ratio': mean_or_none(
            [r['diagnostics']['target']['duplicate_ratio'] for r in records
             if r.get('frames_with_mask')]),
    }
    for record in records:
        diagnostics = record['diagnostics']
        add_to_histogram(agg['hint_histogram'],
                         [hint_tag(h) for h in diagnostics['quality_hints']])
        add_to_histogram(agg['rejection_suggestion_histogram'],
                         diagnostics['rejection_suggestions'].keys())
        separation = diagnostics['target_table_separation']
        if separation is not None:
            state = ('unavailable' if separation['method'] == 'unavailable' else
                     'separated' if separation['separated'] else 'not_separated')
            agg['separation_histogram'][state] += 1
    random_coverages = defaultdict(list)
    for record in records:
        comparison = record.get('sampling_comparison') or {}
        for entry in comparison.get('random', []):
            random_coverages[entry['sample_size']].append(entry['coverage_fraction'])
    agg['sampling_comparison'] = {
        'mean_full_unique_voxels': mean_or_none(
            [r['sampling_comparison']['full']['unique_voxels']
             for r in records if r.get('sampling_comparison')]),
        'mean_random_coverage_by_size': {
            str(size): mean_or_none(covs)
            for size, covs in sorted(random_coverages.items())},
        'mean_roi_only_coverage': mean_or_none(
            [r['sampling_comparison']['roi_only']['coverage_fraction']
             for r in records if r.get('sampling_comparison')
             and r['sampling_comparison'].get('roi_only')]),
    }
    grid_rows = defaultdict(list)
    for record in records:
        for cell in record.get('roi_grid', []):
            grid_rows[(cell['roi_padding_px'], cell['depth_window_m'])].append(cell)
    agg['roi_depth_window_grid'] = [
        {
            'roi_padding_px': pad, 'depth_window_m': window,
            'frames': len(cells),
            'mean_in_window_points': mean_or_none(
                [c['in_window_points'] for c in cells]),
            'mean_in_window_unique_voxels': mean_or_none(
                [c['in_window_unique_voxels'] for c in cells]),
            'mean_window_fraction': mean_or_none([c['window_fraction'] for c in cells]),
            'mean_valid_ratio_in_bbox': mean_or_none(
                [c['valid_ratio_in_bbox'] for c in cells]),
        }
        for (pad, window), cells in sorted(grid_rows.items())]
    agg['hint_histogram'] = dict(sorted(agg['hint_histogram'].items()))
    agg['rejection_suggestion_histogram'] = dict(
        sorted(agg['rejection_suggestion_histogram'].items()))
    agg['separation_histogram'] = dict(sorted(agg['separation_histogram'].items()))
    return agg


def print_report(summary, sampling_sizes):
    print(f"\nframes_total={summary['frames_total']}  "
          f"frames_with_mask={summary['frames_with_mask']}  "
          f"frames_error={summary['frames_error']}")
    for source, stats in summary['per_source'].items():
        print(f"  [{source}] frames={stats['frames']} "
              f"with_mask={stats['frames_with_mask']} "
              f"mean_valid_depth_ratio="
              f"{stats['mean_valid_depth_ratio'] if stats['mean_valid_depth_ratio'] is not None else 'n/a'}")
    print('hint_histogram:')
    for tag, count in summary['hint_histogram'].items():
        print(f"  {count:5d}  {tag}")
    print('rejection_suggestion_histogram:')
    for key, count in summary['rejection_suggestion_histogram'].items():
        print(f"  {count:5d}  {key}")
    print('separation_histogram:', summary['separation_histogram'])
    print('sampling comparison (mean coverage of full unique voxels):')
    sampling = summary['sampling_comparison']
    if sampling.get('mean_full_unique_voxels') is not None:
        print(f"  full cloud unique voxels: {sampling['mean_full_unique_voxels']:.0f}")
    for size in sampling_sizes:
        value = sampling['mean_random_coverage_by_size'].get(str(size))
        print(f"  random n={size:>6}: {value if value is None else f'{value:.3f}'}")
    value = sampling.get('mean_roi_only_coverage')
    print(f"  roi-only       : {value if value is None else f'{value:.3f}'}")
    if summary['roi_depth_window_grid']:
        print('ROI padding x depth window grid (means over frames):')
        header = (f"  {'pad_px':>6} {'win_m':>6} {'in_win_pts':>12} "
                  f"{'unique_vox':>12} {'win_frac':>9} {'bbox_valid':>12}")
        print(header)
        for cell in summary['roi_depth_window_grid']:
            def fmt(value, spec=''):
                return 'n/a' if value is None else format(value, spec)
            print(f"  {cell['roi_padding_px']:>6} {cell['depth_window_m']:>6.2f} "
                  f"{fmt(cell['mean_in_window_points'], '.0f'):>12} "
                  f"{fmt(cell['mean_in_window_unique_voxels'], '.0f'):>12} "
                  f"{fmt(cell['mean_window_fraction'], '.3f'):>9} "
                  f"{fmt(cell['mean_valid_ratio_in_bbox'], '.3f'):>12}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--records-root', default='records/graspnet_gazebo',
                        help='directory searched recursively for frame.npz')
    parser.add_argument('--extra-glob', action='append', default=[],
                        help='extra glob pattern(s), e.g. real-robot frames')
    parser.add_argument('--out-dir', default='records/frame_diagnostics_20261111')
    parser.add_argument('--roi-paddings', nargs='+', type=int, default=[20, 40, 80],
                        help='pixel paddings around the mask bbox to compare')
    parser.add_argument('--depth-windows', nargs='+', type=float,
                        default=[0.04, 0.08],
                        help='depth tolerance windows (m) around the median '
                             'target depth, mirroring depth_selection defaults')
    parser.add_argument('--voxel-m', type=float, default=0.0025)
    parser.add_argument('--sample-sizes', nargs='+', type=int,
                        default=[2000, 5000, 20000])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--limit', type=int, default=None,
                        help='process at most N frames (smoke runs)')
    args = parser.parse_args()

    paths = find_frames(args.records_root, args.extra_glob)
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        parser.error('no frame.npz found; check --records-root/--extra-glob')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    errors = []
    for index, path in enumerate(paths):
        source = infer_source(path)
        try:
            xyz, mask = load_frame(path)
            diagnostics = compute_frame_diagnostics(
                xyz, mask, voxel_m=args.voxel_m)
            valid = np.isfinite(xyz.astype(np.float64)).all(axis=2) & \
                (xyz[:, :, 2] > 0)
            record = {
                'path': path, 'source': source,
                'frames_with_mask': bool(mask is not None and mask.any()),
                'diagnostics': diagnostics,
                'roi_grid': roi_depth_window_grid(
                    xyz.astype(np.float64), mask if mask is not None
                    else np.zeros(xyz.shape[:2], bool), valid,
                    args.roi_paddings, args.depth_windows, args.voxel_m),
                'sampling_comparison': compare_sampling(
                    xyz, mask, sample_sizes=args.sample_sizes,
                    voxel_m=args.voxel_m, seed=args.seed),
            }
            records.append(record)
        except Exception as exc:  # noqa: BLE001 - keep replaying other frames
            errors.append({'path': path, 'source': source,
                           'error': f'{type(exc).__name__}: {exc}'})
        if (index + 1) % 25 == 0 or index + 1 == len(paths):
            print(f'processed {index + 1}/{len(paths)} '
                  f'({len(errors)} errors)', flush=True)

    per_source = {}
    for source in sorted({r['source'] for r in records} |
                         {e['source'] for e in errors}):
        source_records = [r for r in records if r['source'] == source]
        stats = aggregate(source_records)
        stats['frames_error'] = sum(1 for e in errors if e['source'] == source)
        per_source[source] = stats

    full = aggregate(records)
    summary = {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'settings': {
            'records_root': args.records_root,
            'extra_globs': args.extra_glob,
            'voxel_m': args.voxel_m,
            'roi_paddings_px': args.roi_paddings,
            'depth_windows_m': args.depth_windows,
            'sample_sizes': args.sample_sizes,
            'seed': args.seed,
        },
        'frames_total': len(records) + len(errors),
        'frames_with_mask': sum(1 for r in records if r['frames_with_mask']),
        'frames_error': len(errors),
        'hint_histogram': full['hint_histogram'],
        'rejection_suggestion_histogram': full['rejection_suggestion_histogram'],
        'separation_histogram': full['separation_histogram'],
        'sampling_comparison': full['sampling_comparison'],
        'roi_depth_window_grid': full['roi_depth_window_grid'],
        'per_source': per_source,
        'errors': errors,
    }

    jsonl_path = out_dir / 'frames.jsonl'
    with jsonl_path.open('w') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        for error in errors:
            stream.write(json.dumps(error, ensure_ascii=False) + '\n')
    summary_path = out_dir / 'summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(f'wrote {jsonl_path} and {summary_path}')
    print_report(summary, args.sample_sizes)
    return 0


if __name__ == '__main__':
    sys.exit(main())
