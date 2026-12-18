#!/usr/bin/env python3
"""Run a read-only GraspNet pipeline on one saved RGB-D frame.

Simulation mode converts and revalidates candidates using matching recorded
metadata and an observation. Real mode optionally converts synchronized captures
to unvalidated base-frame previews.
No ROS command, controller or robot connection is created by this script.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/piperx_lab'))
from piperx_lab.observation_diagnostics import compute_frame_diagnostics


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run_stage(name, cmd, output, timeout):
    started = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                              timeout=timeout, env=os.environ.copy())
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'{name}: timeout after {timeout}s') from exc
    (output / f'{name}.log').write_text(proc.stdout + '\n' + proc.stderr)
    if proc.returncode:
        raise RuntimeError(f'{name}: exited {proc.returncode}; see {name}.log')
    return round(time.monotonic() - started, 3)


def validate_frame(path):
    with np.load(path, allow_pickle=False) as data:
        if not {'xyz', 'color', 'mask'} <= set(data.files):
            raise ValueError('frame must contain organized xyz, color and target mask')
        xyz, color, mask = np.asarray(data['xyz']), np.asarray(data['color']), np.asarray(data['mask'], bool)
        if xyz.ndim != 3 or xyz.shape[2] != 3 or color.shape != xyz.shape or mask.shape != xyz.shape[:2]:
            raise ValueError('frame xyz, color and mask shapes do not match')
        if not mask.any():
            raise ValueError('target mask is empty')
        stamp = np.asarray(data['stamp']).tolist() if 'stamp' in data else None
        if not (mask & np.isfinite(xyz).all(axis=2) & (xyz[..., 2] > 0)).any():
            raise ValueError('target has no valid depth points')
        return compute_frame_diagnostics(xyz, mask), stamp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, choices=('gazebo', 'real'))
    p.add_argument('--frame', required=True, type=Path)
    p.add_argument('--metadata', type=Path, help='Matching simulated or real capture metadata')
    p.add_argument('--observation', type=Path, help='Matching Gazebo observation JSON')
    p.add_argument('--out', required=True, type=Path, help='New output directory')
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'third_party/graspnet-baseline/checkpoints/checkpoint-rs.tar')
    p.add_argument('--roi-padding', type=int, default=40)
    p.add_argument('--depth-window', type=float, default=.08)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--plan-sim', action='store_true', help='Plan-only preview in an existing isolated Gazebo domain 183')
    p.add_argument('--resume-sim-for-plan', action='store_true', help='Resume paused simulation clock before planning')
    p.add_argument('--diagnose-ik', action='store_true', help='Compare collision-free IK seeds in simulation preview')
    p.add_argument('--robot-friendly', action='store_true', help='Test local pose variants in simulation preview')
    p.add_argument('--original-wide-search', action='store_true', help='Validate original candidates before applying the planning budget')
    p.add_argument('--spatial-pregrasp', action='store_true', help='Preview spatial pregrasps and collision-checked nonlinear approach')
    p.add_argument('--sim-approach-demo', action='store_true', help='Execute only the first valid approach in isolated Gazebo')
    p.add_argument('--flexible-lift-preview', action='store_true', help='Preview diagonal upward lifts as well as vertical')
    p.add_argument('--task-lift-preview', action='store_true', help='Plan with a hypothetical attached object')
    p.add_argument('--replay-predictions', type=Path, help='Use existing Nx17 raw predictions; skip neural inference')
    args = p.parse_args()
    if args.diagnose_ik and not args.plan_sim:
        p.error('--diagnose-ik requires --plan-sim')
    if args.robot_friendly and not args.plan_sim:
        p.error('--robot-friendly requires --plan-sim')
    if args.original_wide_search and (not args.plan_sim or args.robot_friendly):
        p.error('--original-wide-search requires --plan-sim and cannot be combined with --robot-friendly')
    if args.spatial_pregrasp and not args.original_wide_search:
        p.error('--spatial-pregrasp requires --original-wide-search')
    if args.sim_approach_demo and not args.spatial_pregrasp:
        p.error('--sim-approach-demo requires --spatial-pregrasp')
    if args.flexible_lift_preview and (not args.plan_sim or args.sim_approach_demo):
        p.error('--flexible-lift-preview requires plan-only simulation')
    if args.task_lift_preview and (not args.plan_sim or args.sim_approach_demo or args.flexible_lift_preview):
        p.error('--task-lift-preview requires plan-only simulation and excludes flexible-lift-preview')
    if args.resume_sim_for_plan and not args.plan_sim:
        p.error('--resume-sim-for-plan requires --plan-sim')
    if args.plan_sim and (args.source != 'gazebo' or args.replay_predictions):
        p.error('--plan-sim requires gazebo mode and fresh inference, not replayed predictions')
    if args.plan_sim and os.environ.get('ROS_DOMAIN_ID') != '183':
        p.error('--plan-sim requires the isolated simulation ROS_DOMAIN_ID=183')
    if args.source == 'gazebo' and (not args.metadata or not args.observation):
        p.error('gazebo mode requires matching --metadata and --observation')
    if args.source == 'real' and args.observation:
        p.error('real mode does not accept simulation observations')
    if args.roi_padding < 0 or not np.isfinite(args.depth_window) or args.depth_window <= 0:
        p.error('ROI padding must be non-negative and depth window positive')
    try:
        args.out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        p.error('output directory already exists; choose a new directory')
    output = args.out.resolve()
    summary = {'source': args.source, 'status': 'running', 'stage': 'frame',
               'robot_commands_sent': False, 'live_data': False,
               'candidate_frame': 'camera optical frame', 'collision_checked': False,
               'reachability_checked': False, 'stages': {}, 'errors': [],
               'warning': 'Offline research only; candidate poses are not motion commands.'}
    try:
        frame = args.frame.resolve(strict=True)
        diagnostics, stamp = validate_frame(frame)
        (output / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + '\n')
        summary.update(frame=str(frame), frame_sha256=sha256(frame), frame_stamp=stamp,
                       observation_quality='advisory_only', quality_hints=diagnostics['quality_hints'])
        summary['stages']['frame'] = 'ok'
        if args.source == 'gazebo':
            metadata, observation = args.metadata.resolve(strict=True), args.observation.resolve(strict=True)
            meta = json.loads(metadata.read_text())
            obs = json.loads(observation.read_text())
            if stamp is None or len(stamp) != 2 or meta.get('sample_stamp') != {'sec': stamp[0], 'nanosec': stamp[1]}:
                raise ValueError('frame timestamp does not match metadata')
            if obs.get('stamp') != meta['sample_stamp'] or obs.get('status') != 'ok':
                raise ValueError('observation timestamp/status does not match frame')
            if obs.get('base_frame') != meta.get('base_frame') or obs.get('camera_frame') != meta.get('camera_frame'):
                raise ValueError('observation coordinate frames do not match metadata')
            try:
                obs_tf = np.asarray(obs['T_base_camera'], dtype=float)
                meta_tf = np.asarray(meta['T_base_camera'], dtype=float)
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError('observation or metadata lacks a valid camera transform') from exc
            if obs_tf.shape != (4, 4) or meta_tf.shape != (4, 4) or not np.allclose(obs_tf, meta_tf, atol=1e-8):
                raise ValueError('observation camera transform does not match metadata')
            summary.update(metadata=str(metadata), metadata_sha256=sha256(metadata),
                           observation=str(observation), observation_sha256=sha256(observation))
        summary['stage'] = 'inference'
        if args.replay_predictions:
            predictions = args.replay_predictions.resolve(strict=True)
            summary['inference_mode'] = 'recorded_predictions'
            summary['prediction_frame_provenance'] = 'unverified_external_file'
            summary['predictions_sha256'] = sha256(predictions)
            raw = np.load(predictions, allow_pickle=False)
            if raw.ndim != 2 or raw.shape[1] != 17:
                raise ValueError('recorded predictions must have shape Nx17')
            summary['raw_predictions_count'] = int(len(raw))
            summary['stages']['inference'] = 'replayed'
        else:
            checkpoint = args.checkpoint.resolve(strict=True)
            summary['checkpoint_sha256'] = sha256(checkpoint)
            infer_dir = output / 'inference'
            cmd = [str(ROOT / '.graspnet-venv/bin/python'), str(ROOT / 'scripts/graspnet_offline_demo.py'),
                   '--input', str(frame), '--input-kind', 'gazebo' if args.source == 'gazebo' else 'c1w',
                   '--checkpoint', str(checkpoint), '--output', str(infer_dir),
                   '--roi-from-mask', str(args.roi_padding), '--roi-depth-window', str(args.depth_window),
                   '--seed', str(args.seed)]
            summary['inference_seconds'] = run_stage('inference', cmd, output, 180)
            predictions = infer_dir / 'grasps_all.npy'
            inference = json.loads((infer_dir / 'result.json').read_text())
            summary['raw_predictions_count'] = inference['raw_predictions_count']
            summary['inference_mode'] = 'graspnet'
            summary['prediction_frame_provenance'] = 'generated_from_frame_in_this_run'
            summary['geometry_checked_prediction_count'] = inference['predictions_count_after_geometry_check']
            summary['stages']['inference'] = 'ok'
        if args.source == 'gazebo':
            summary['stage'] = 'candidate_conversion'
            candidates = output / 'candidates.json'
            run_stage('conversion', [sys.executable, str(ROOT / 'scripts/prepare_graspnet_sim_candidates.py'),
                '--frame', str(frame), '--metadata', str(metadata), '--grasps', str(predictions),
                '--out', str(candidates), *(['--max-model-grasps', '1000', '--observation', str(observation)]
                                             if args.original_wide_search else []),
                *(['--spatial-pregrasp'] if args.spatial_pregrasp else [])], output, 45)
            data = json.loads(candidates.read_text())
            if args.original_wide_search:
                summary['early_revalidation'] = data.get('early_revalidation')
                summary['selected_model_count'] = len({c['model_id'] for c in data['candidates']})
            summary['candidate_frame'] = 'base_link'
            summary['candidate_count'] = len(data['candidates'])
            summary['conversion_rejections'] = {}
            for item in data.get('rejected_predictions', []):
                reason = item.get('reason', 'unknown')
                summary['conversion_rejections'][reason] = summary['conversion_rejections'].get(reason, 0) + 1
            summary['stages']['candidate_conversion'] = 'ok'
            if data['candidates']:
                summary['stage'] = 'candidate_revalidation'
                validated = output / 'candidates_validated.json'
                run_stage('revalidation', [sys.executable, str(ROOT / 'scripts/validate_grasp_candidates.py'),
                    '--candidates', str(candidates), '--observation', str(observation), '--out', str(validated),
                    *(['--robot-friendly'] if args.robot_friendly else [])], output, 45)
                checked = json.loads(validated.read_text())
                if args.robot_friendly:
                    summary['pose_variant_summary'] = checked.get('pose_variant_summary')
                summary['revalidation_performed'] = checked['candidates_revalidated']
                summary['revalidation_rejections'] = checked['rejection_summary']
                summary['revalidated_candidate_count'] = (sum(not c.get('rejection_reason') for c in checked['candidates'])
                    if checked['candidates_revalidated'] else None)
                summary['stages']['candidate_revalidation'] = 'ok' if checked['candidates_revalidated'] else 'not_available'
            else:
                summary['revalidated_candidate_count'] = 0
                summary['stages']['candidate_revalidation'] = 'skipped_no_candidates'
            count = summary.get('revalidated_candidate_count')
            summary['status'] = ('revalidation_unavailable' if count is None else
                                 'complete' if count else 'no_revalidated_candidates')
            if args.plan_sim and count:
                summary['stage'] = 'simulation_planning_preview'
                preview_path = output / 'planning_preview.json'
                if args.resume_sim_for_plan:
                    run_stage('resume_sim', ['ros2', 'service', 'call', '/unpause_physics',
                        'std_srvs/srv/Empty', '{}'], output, 15)
                run_stage('planning_preview', [sys.executable, str(ROOT / 'sim/gazebo/grasp/run_grasp.py'),
                    *(['--sim-approach-demo'] if args.sim_approach_demo else ['--plan-only']), '--vision-observation', str(observation),
                    '--graspnet-candidates', str(validated), '--out', str(preview_path),
                    *(['--diagnose-ik'] if args.diagnose_ik else []),
                    *(['--nonlinear-approach'] if args.spatial_pregrasp else []),
                    *(['--flexible-lift-preview'] if args.flexible_lift_preview else []),
                    *(['--task-lift-preview'] if args.task_lift_preview else [])], output, 300)
                preview = json.loads(preview_path.read_text())
                if args.sim_approach_demo:
                    if preview.get('status') != 'sim_approach_demo_complete' or not preview.get('robot_commands_sent'):
                        raise RuntimeError('simulated approach was not completed')
                    summary.update(status='sim_approach_demo_complete', simulator_commands_sent=True,
                                   stages_attempted=preview.get('stages'),
                                   approach_method=preview.get('approach_method'),
                                   warning='Gazebo approach only; no physical robot, no close or lift.')
                    summary['stages']['simulation_approach_demo'] = 'ok'
                    summary['stage'] = 'finished'
                    (output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
                    print(json.dumps(summary, ensure_ascii=False, indent=2))
                    return 0
                if preview.get('status') != 'preview_complete' or preview.get('robot_commands_sent'):
                    raise RuntimeError('planning preview did not complete without controller commands')
                summary['stages']['simulation_planning_preview'] = 'ok'
                summary['planning_attempted_count'] = preview['planning_total']
                summary['planning_passed_count'] = preview['planning_passed_count']
                if args.robot_friendly:
                    methods = {c['id']: c.get('method', 'original') for c in checked['candidates']}
                    summary['planning_by_kind'] = {}
                    for attempt in preview['candidate_attempts']:
                        kind = 'variant' if methods.get(attempt.get('id')) == 'bounded_tip_rotation' else 'original'
                        group = summary['planning_by_kind'].setdefault(kind, {'attempted': 0, 'passed': 0})
                        if attempt.get('status') in ('selected', 'rejected'):
                            group['attempted'] += 1
                            group['passed'] += attempt.get('status') == 'selected'
                summary['reachability_checked'] = True
                summary['collision_checked'] = True
                summary['planning_preview_path'] = str(preview_path)
                summary['planning_limitations'] = preview['preview_limitations']
                summary['status'] = ('planning_preview_passed' if preview['planning_passed_count']
                                     else 'no_plannable_candidates')
            elif args.plan_sim:
                summary['stages']['simulation_planning_preview'] = 'skipped_no_revalidated_candidates'
        else:
            summary['status'] = 'predictions_unvalidated' if summary['raw_predictions_count'] else 'no_predictions'
            summary['warning'] = ('Real camera-frame research predictions only; no TCP conversion, '
                                  'collision or reachability checks, no robot commands.')
            if args.metadata and summary['raw_predictions_count']:
                summary['stage'] = 'real_candidate_conversion'
                candidates = output / 'candidates_real_preview.json'
                metadata = args.metadata.resolve(strict=True)
                run_stage('real_conversion', [sys.executable,
                    str(ROOT / 'scripts/prepare_graspnet_real_candidates.py'),
                    '--frame', str(frame), '--metadata', str(metadata),
                    '--grasps', str(predictions), '--out', str(candidates)], output, 45)
                converted = json.loads(candidates.read_text())
                summary.update(status='real_conversion_preview_only', candidate_frame='base_link',
                    candidate_count=len(converted['candidates']), metadata=str(metadata),
                    metadata_sha256=sha256(metadata), candidate_path=str(candidates),
                    warning='Research preview only: opening unmeasured, geometry unverified, '
                            'no collision or reachability checks, no robot commands.')
                summary['stages']['real_candidate_conversion'] = 'ok'
        summary['stage'] = 'finished'
    except (OSError, ValueError, KeyError, RuntimeError, json.JSONDecodeError) as exc:
        summary['status'] = 'failed'
        summary['errors'].append(str(exc))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if summary['status'] == 'failed' else 0


if __name__ == '__main__':
    raise SystemExit(main())
