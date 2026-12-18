#!/usr/bin/env python3
"""One-command isolated Gazebo RGB-D -> GraspNet -> MoveIt plan preview.

Spawns its own domain-183 simulator, captures a fresh RGB-D observation,
pauses physics during inference/planning, and cleans up its own process group.
No trajectory or gripper commands are sent; it never connects to real CAN.
"""
import argparse
import json
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def invoke(cmd, log, env, timeout):
    result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    log.write_text(result.stdout + '\n' + result.stderr)
    if result.returncode:
        raise RuntimeError(f'{log.name}: exited {result.returncode}; see log')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True, help='New output directory')
    p.add_argument('--seed', type=int, default=20261111)
    p.add_argument('--gui', action='store_true', help='Show Gazebo during preview')
    p.add_argument('--diagnose-ik', action='store_true', help='Compare geometric IK and collision checks')
    p.add_argument('--robot-friendly', action='store_true', help='Compare bounded pose variants in simulation')
    p.add_argument('--original-wide-search', action='store_true', help='Search more unmodified GraspNet grasps')
    p.add_argument('--spatial-pregrasp', action='store_true', help='Plan varied pregrasps and curved approaches')
    p.add_argument('--sim-approach-demo', action='store_true', help='Execute one approach in isolated Gazebo')
    p.add_argument('--flexible-lift-preview', action='store_true', help='Preview oblique upward lifts')
    p.add_argument('--task-lift-preview', action='store_true', help='Plan an upward path with a hypothetical attached object')
    p.add_argument('--hold-open', type=int, default=0, help='Keep simulator open this many seconds after the demo')
    p.add_argument('--roi-padding', type=int, default=40)
    args = p.parse_args()
    if args.roi_padding < 0:
        p.error('ROI padding must be non-negative')
    with socket.socket() as sock:
        sock.settimeout(.3)
        if sock.connect_ex(('127.0.0.1', 11371)) == 0:
            p.error('simulation port 11371 is in use; existing scene was left untouched')
    try:
        args.out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        p.error('output directory already exists')
    out = args.out.resolve()
    rng = random.Random(args.seed)
    env = os.environ.copy()
    env.update(ROS_DOMAIN_ID='183', ROS_LOCALHOST_ONLY='1',
               GAZEBO_MASTER_URI='http://127.0.0.1:11371', PIPER_SIM_RGBD='1',
               PIPER_SIM_HEADLESS='0' if args.gui else '1', PIPER_SIM_ARM_PID='1',
               PIPER_SIM_CONTROL_RATE='1000', PIPER_SIM_MIN_CONTACT_DEPTH='0',
               PIPER_SIM_FINGER_KP='300', PIPER_SIM_FRICTION='2',
               PIPER_SIM_OBJECT_SHAPE='cube', PIPER_SIM_OBJECT_DIMS='0.0339,0.027,0.0766',
               PIPER_SIM_OBJECT_YAW_DEG='-130.96',
               PIPER_SIM_OBJECT_X=str(rng.uniform(.40, .50)),
               PIPER_SIM_OBJECT_Y=str(rng.uniform(-.05, .05)))
    # Frame rendering needs the machine's display, including headless gzserver.
    if Path('/tmp/.X11-unix/X1').exists():
        env.setdefault('DISPLAY', ':1')
        authority = Path('/run/user/1000/gdm/Xauthority')
        if authority.exists():
            env.setdefault('XAUTHORITY', str(authority))
    report = {'status': 'running', 'stage': 'startup', 'seed': args.seed,
              'simulator_only': True, 'robot_commands_sent': False,
              'scene_truth_used_for_planning': False, 'errors': []}
    scene = None
    try:
        with (out / 'scene.log').open('w') as log:
            scene = subprocess.Popen(['bash', 'scripts/start_gazebo_grasp.sh'], cwd=ROOT,
                                     env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        deadline = time.monotonic() + 75
        while time.monotonic() < deadline:
            if scene.poll() is not None:
                raise RuntimeError('simulator exited before startup; see scene.log')
            if 'Isolated contact simulation ready' in (out / 'scene.log').read_text(errors='replace'):
                break
            time.sleep(.25)
        else:
            raise RuntimeError('simulator startup timed out')
        report['stage'] = 'capture'
        invoke([sys.executable, str(ROOT / 'sim/gazebo/grasp/capture_graspnet.py'),
                '--out', str(out / 'frame.npz'), '--timeout', '35', '--observation-mode', 'generic'],
               out / 'capture.log', env, 50)
        report['stage'] = 'pause'
        invoke(['ros2', 'service', 'call', '/pause_physics', 'std_srvs/srv/Empty', '{}'],
               out / 'pause.log', env, 15)
        report['stage'] = 'pipeline'
        cmd = [sys.executable, str(ROOT / 'scripts/graspnet_pipeline.py'),
               '--source', 'gazebo', '--frame', str(out / 'frame.npz'),
               '--metadata', str(out / 'frame.json'), '--observation', str(out / 'frame_observation.json'),
               '--out', str(out / 'pipeline'), '--roi-padding', str(args.roi_padding), '--plan-sim',
               '--resume-sim-for-plan', *(['--diagnose-ik'] if args.diagnose_ik else []),
               *(['--robot-friendly'] if args.robot_friendly else []),
               *(['--original-wide-search'] if args.original_wide_search else []),
               *(['--spatial-pregrasp'] if args.spatial_pregrasp else []),
               *(['--sim-approach-demo'] if args.sim_approach_demo else []),
               *(['--flexible-lift-preview'] if args.flexible_lift_preview else []),
               *(['--task-lift-preview'] if args.task_lift_preview else [])]
        invoke(cmd, out / 'pipeline.log', env, 420)
        pipeline = json.loads((out / 'pipeline/summary.json').read_text())
        report.update(status=pipeline['status'], stage='finished', pipeline_summary=str(out / 'pipeline/summary.json'),
                      simulator_commands_sent=pipeline.get('simulator_commands_sent', False),
                      candidate_count=pipeline.get('candidate_count'),
                      revalidated_candidate_count=pipeline.get('revalidated_candidate_count'),
                      planning_attempted_count=pipeline.get('planning_attempted_count', 0),
                      planning_passed_count=pipeline.get('planning_passed_count', 0),
                      planning_limitations=pipeline.get('planning_limitations', []))
        if args.hold_open > 0:
            print(f'Gazebo remains open for {args.hold_open} seconds', flush=True)
            time.sleep(min(args.hold_open, 600))
    except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError, KeyError) as exc:
        report['status'] = 'failed'
        report['errors'].append(str(exc))
    finally:
        if scene is not None and scene.poll() is None:
            os.killpg(scene.pid, signal.SIGINT)
            try:
                scene.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(scene.pid, signal.SIGKILL)
                scene.wait(timeout=3)
        (out / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return int(report['status'] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
