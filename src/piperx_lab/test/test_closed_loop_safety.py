"""Closed-loop safety and fusion-integration tests. No ROS required.

Covers:
- the pure approach-continuation decision branches (SUSPEND / CONTINUE /
  REPLAN / ABORT) from sim/gazebo/grasp/closed_loop_decisions.py;
- the pure bundle-freshness predicates from bundle_freshness.py;
- the perception service's default observation age bound (AST level, the
  module needs a ROS runtime to import);
- the fusion of two synthetic views really producing a merged voxel model;
- the support-point merge that feeds fused voxels into revalidation;
- the experiment runner owning only its own processes (no broad pkill).
"""
import ast
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from piperx_lab.observation_fusion import FusedObservation, fuse_view, summarize

ROOT = Path(__file__).resolve().parents[3]
GRASP_DIR = ROOT / 'sim/gazebo/grasp'
for path in (str(ROOT / 'src/piperx_lab'), str(GRASP_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import bundle_freshness  # noqa: E402
import closed_loop_decisions  # noqa: E402
from closed_loop_decisions import (  # noqa: E402
    decide_approach_continuation, merge_support_points)

PERCEPTION_SERVICE = GRASP_DIR / 'perception_service.py'
RUN_CLOSED_LOOP = GRASP_DIR / 'run_closed_loop.py'
EXPERIMENT_SCRIPT = ROOT / 'scripts/run_active_perception_experiment.py'


def make_update(center, view_id='appr0', stamp=(100, 0)):
    return {'ok': True, 'request_id': 7, 'view_id': view_id,
            'observation': {'obb_center_base_m': list(center),
                            'stamp': {'sec': stamp[0], 'nanosec': stamp[1]},
                            'view_id': view_id}}


# ---------- approach continuation decision ----------

class TestDecideApproachContinuation:

    LAST = np.array([0.45, 0.0, 0.03])

    def test_missing_update_suspends(self):
        for update in (None, {}, {'ok': False, 'error': 'timeout'}):
            decision = decide_approach_continuation(
                self.LAST, update, 0.012, 0.09, [])
            assert decision['action'] == 'SUSPEND'
            assert decision['reason'] == 'perception_update_missing'

    def test_small_displacement_continues(self):
        update = make_update([0.454, 0.002, 0.031])  # ~4 mm XY
        decision = decide_approach_continuation(
            self.LAST, update, 0.012, 0.09, [])
        assert decision['action'] == 'CONTINUE'
        assert decision['displacement_m'] <= 0.012

    def test_displacement_exactly_at_threshold_continues(self):
        # hysteresis bound is inclusive: exactly threshold is per-frame noise
        update = make_update([0.45, 0.012, 0.03])
        decision = decide_approach_continuation(
            self.LAST, update, 0.012, 0.09, [])
        assert decision['action'] == 'CONTINUE'

    def test_vertical_shift_alone_continues(self):
        # displacement is judged on XY only (the grasp plane), as before
        update = make_update([0.45, 0.0, 0.09])
        decision = decide_approach_continuation(
            self.LAST, update, 0.012, 0.09, [])
        assert decision['action'] == 'CONTINUE'

    def test_large_displacement_with_candidates_replans(self):
        update = make_update([0.48, 0.02, 0.03])
        fresh = [np.array([0.48, 0.02, 0.03]), np.array([0.479, 0.021, 0.03])]
        decision = decide_approach_continuation(
            self.LAST, update, 0.012, 0.09, fresh)
        assert decision['action'] == 'REPLAN'
        assert decision['fresh_candidate_count'] == 2

    def test_large_displacement_without_candidates_aborts(self):
        update = make_update([0.48, 0.02, 0.03])
        decision = decide_approach_continuation(
            self.LAST, update, 0.012, 0.09, [])
        assert decision['action'] == 'ABORT'
        assert decision['reason'] == 'no_evidence'
        assert 'no fresh candidate' in decision['detail']

    def test_invalid_center_suspends(self):
        update = make_update([float('nan'), 0.0, 0.0])
        decision = decide_approach_continuation(
            self.LAST, update, 0.012, 0.09, [])
        assert decision['action'] == 'SUSPEND'


# ---------- bundle freshness ----------

class TestBundleFreshness:

    def test_normal_age_ok(self):
        assert bundle_freshness.bundle_age_ok(100.0, 100.2, 0.5, 0.1)

    def test_expired_not_ok(self):
        assert not bundle_freshness.bundle_age_ok(100.0, 100.6, 0.5, 0.1)

    def test_exactly_max_age_ok(self):
        assert bundle_freshness.bundle_age_ok(100.0, 100.5, 0.5, 0.1)

    def test_future_within_sync_tolerance_ok(self):
        assert bundle_freshness.bundle_age_ok(100.1, 100.0, 0.5, 0.1)

    def test_future_beyond_sync_tolerance_rejected(self):
        assert not bundle_freshness.bundle_age_ok(100.2, 100.0, 0.5, 0.1)

    def test_non_finite_rejected(self):
        assert not bundle_freshness.bundle_age_ok(float('nan'), 100.0, 0.5)
        assert not bundle_freshness.bundle_age_ok(100.0, float('inf'), 0.5)

    def test_stale_reason_message(self):
        reason = bundle_freshness.stale_reason(100.0, 100.6, 0.5)
        assert reason is not None and 'stale image age' in reason
        assert bundle_freshness.stale_reason(100.0, 100.5, 0.5) is None

    def test_future_reason_message(self):
        reason = bundle_freshness.future_stamp_reason(100.3, 100.0, 0.1)
        assert reason is not None and 'future image stamp' in reason
        assert bundle_freshness.future_stamp_reason(100.05, 100.0, 0.1) is None

    def test_pair_sync(self):
        assert bundle_freshness.pair_sync_error_reason(100.0, 100.05, 0.1) is None
        reason = bundle_freshness.pair_sync_error_reason(100.0, 100.2, 0.1)
        assert reason is not None and 'sync error' in reason

    def test_age_s(self):
        assert math.isclose(bundle_freshness.age_s(99.7, 100.0), 0.3)


# ---------- perception service default age (AST: module imports ROS) ----------

def _assign_constant_default(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.value
    return None


class TestPerceptionServiceAgeContract:

    @pytest.fixture(scope='class')
    def tree(self):
        return ast.parse(PERCEPTION_SERVICE.read_text(), str(PERCEPTION_SERVICE))

    def test_class_constant_defaults_to_half_second(self, tree):
        value = _assign_constant_default(tree, 'MAX_OBSERVATION_AGE_S')
        assert value is not None, 'MAX_OBSERVATION_AGE_S constant missing'
        # float(os.environ.get('PIPERX_MAX_OBSERVATION_AGE_S', '0.5'))
        env_get = value.args[0] if isinstance(value, ast.Call) else None
        assert env_get is not None and len(env_get.args) == 2
        assert env_get.args[1].value == '0.5'

    def test_process_default_uses_class_constant(self, tree):
        """The payload field only tightens; the default IS the constant."""
        hits = []
        for node in ast.walk(tree):
            if (isinstance(node, ast.IfExp)
                    and isinstance(node.orelse, ast.Attribute)
                    and node.orelse.attr == 'MAX_OBSERVATION_AGE_S'):
                hits.append(node)
        assert hits, 'process() must fall back to MAX_OBSERVATION_AGE_S'
        requested = any(
            isinstance(hit.body, ast.Call)
            and getattr(hit.body.func, 'id', None) == 'min'
            and any(isinstance(a, ast.Attribute)
                    and a.attr == 'MAX_OBSERVATION_AGE_S' for a in hit.body.args)
            for hit in hits)
        assert requested, 'an explicit max_bundle_age_s may only tighten the bound'
        source = PERCEPTION_SERVICE.read_text()
        assert "payload.get('max_bundle_age_s')" in source

    def test_service_reports_stream_gaps_and_point_source(self):
        source = PERCEPTION_SERVICE.read_text()
        assert source.count("'stream_gaps'") >= 2  # success and fail paths
        assert "'revalidation_point_source'" in source


class TestClosedLoopIntegrationPoints:
    """AST-parse plus presence of the fusion/safety contract hooks."""

    def test_closed_loop_parses(self):
        ast.parse(RUN_CLOSED_LOOP.read_text(), str(RUN_CLOSED_LOOP))

    def test_closed_loop_sends_age_and_fused_points(self):
        source = RUN_CLOSED_LOOP.read_text()
        assert "'max_bundle_age_s'" in source
        assert "'fused_points_base'" in source
        assert "decide_approach_continuation" in source

    def test_perception_lost_suspends_instead_of_proceeding(self):
        source = RUN_CLOSED_LOOP.read_text()
        assert "'approach_suspended_perception_lost'" in source
        assert 'appr{segment}re' in source  # one re-observation before stop

    def test_hold_and_evaluate_have_own_stages(self):
        source = RUN_CLOSED_LOOP.read_text()
        assert "executor.main_stage[0] = 'hold'" in source
        assert "executor.main_stage[0] = 'evaluate'" in source

    def test_report_carries_acceptance_fields(self):
        source = RUN_CLOSED_LOOP.read_text()
        assert "report['fused_points_in_candidate_generation'] = False" in source
        assert "report['fused_points_in_candidate_revalidation']" in source
        assert "'current_frame_camera_roi'" in source
        assert "'collision_target_source'" in source
        assert "'perception_stream_gaps'" in source


# ---------- fused support-point merge ----------

class TestMergeSupportPoints:

    def test_fused_voxels_added_deduplicated(self):
        current = np.array([[0.0, 0.0, 0.0], [0.0024, 0.0, 0.0]])
        fused = np.array([[0.0, 0.0, 0.0],      # same voxel -> dropped
                          [0.01, 0.0, 0.0],     # novel
                          [0.0026, 0.0, 0.0]])  # rounds to first voxel
        merged, added = merge_support_points(current, fused)
        assert added == 1
        assert len(merged) == len(current) + 1
        assert np.allclose(merged[:len(current)], current)  # current untouched

    def test_no_fused_points_is_identity(self):
        current = np.array([[0.1, 0.2, 0.3]])
        merged, added = merge_support_points(current, None)
        assert added == 0 and np.array_equal(merged, current)
        merged, added = merge_support_points(current, np.zeros((0, 3)))
        assert added == 0 and np.array_equal(merged, current)

    def test_empty_current_adopts_fused(self):
        fused = np.array([[0.01, 0.0, 0.0]])
        merged, added = merge_support_points(np.zeros((0, 3)), fused)
        assert added == 1 and np.array_equal(merged, fused)


# ---------- observation fusion integration (two synthetic views) ----------

def box_surface_points(x0, x1, y0, y1, z0, z1, step=0.004, seed=0):
    """Deterministic samples on a box surface (top, bottom, four sides)."""
    rng = np.random.default_rng(seed)
    xs = np.arange(x0, x1, step)
    ys = np.arange(y0, y1, step)
    zs = np.arange(z0, z1, step)
    faces = []
    for z in (z0, z1):
        gx, gy = np.meshgrid(xs, ys)
        faces.append(np.stack([gx.ravel(), gy.ravel(),
                               np.full(gx.size, z)], axis=-1))
    for y in (y0, y1):
        gx, gz = np.meshgrid(xs, zs)
        faces.append(np.stack([gx.ravel(), np.full(gx.size, y),
                               gz.ravel()], axis=-1))
    for x in (x0, x1):
        gy, gz = np.meshgrid(ys, zs)
        faces.append(np.stack([np.full(gy.size, x), gy.ravel(),
                               gz.ravel()], axis=-1))
    cloud = np.vstack(faces)
    noise = rng.normal(0, 0.0004, cloud.shape)
    return cloud + noise


class TestObservationFusionIntegration:

    def test_two_views_fuse_into_one_measured_model(self):
        fused = FusedObservation()
        view_a = box_surface_points(0.40, 0.44, -0.02, 0.02, 0.0, 0.06, seed=1)
        view_b = box_surface_points(0.40, 0.44, -0.02, 0.02, 0.0, 0.06, seed=7)
        # Give view B a different visible region so it contributes novelty.
        view_b = view_b[view_b[:, 0] > 0.415]

        merge_a = fuse_view(fused, view_a, 'v0', {'sec': 100, 'nanosec': 0},
                            camera_pose_base=np.eye(4).tolist())
        assert merge_a['accepted'] is True
        merge_b = fuse_view(fused, view_b, 'v1', {'sec': 101, 'nanosec': 0},
                            camera_pose_base=np.eye(4).tolist())
        assert merge_b['accepted'] is True
        assert merge_b['novel_voxels'] > 0

        # points are exactly the deduplicated voxel-center set
        keys = {tuple((p / 0.0025).round().astype(np.int64))
                for p in np.vstack([view_a, view_b])}
        assert len(fused.points) == len(keys)
        assert fused.observed_voxels == len(fused.points)
        assert fused.total_views == 2
        assert [v['view_id'] for v in fused.views] == ['v0', 'v1']
        assert fused.views[0]['stamp'] == {'sec': 100, 'nanosec': 0}
        assert fused.hull_volume_m3 > 0.0
        fraction = fused.observed_fraction_inside_hull()
        assert 0.0 < fraction <= 1.0

        summary = summarize(fused)
        payload = json.dumps(summary)  # must be report/JSON safe
        assert json.loads(payload)['points'] == len(fused.points)
        assert len(summary['views']) == 2

    def test_non_overlapping_view_is_rejected_not_fused(self):
        fused = FusedObservation()
        near = box_surface_points(0.40, 0.44, -0.02, 0.02, 0.0, 0.06, seed=2)
        far = box_surface_points(0.80, 0.84, -0.02, 0.02, 0.0, 0.06, seed=3)
        assert fuse_view(fused, near, 'v0', {'sec': 1, 'nanosec': 0})['accepted']
        merge = fuse_view(fused, far, 'v1', {'sec': 2, 'nanosec': 0})
        assert merge['accepted'] is False
        assert merge['reason'] == 'no_overlap_with_fused_model'
        assert fused.total_views == 1  # corrupted frame never merged


# ---------- experiment runner process ownership ----------

class TestExperimentRunnerProcessOwnership:

    def test_no_broad_pkill(self):
        source = EXPERIMENT_SCRIPT.read_text()
        assert 'pkill' not in source

    def test_owns_only_its_own_processes(self):
        source = EXPERIMENT_SCRIPT.read_text()
        assert 'killpg' in source
        assert 'SIGINT' in source and 'SIGKILL' in source
        assert 'proc.wait(timeout=12)' in source

    def test_preflight_checks_port_and_domain(self):
        source = EXPERIMENT_SCRIPT.read_text()
        assert '11371' in source
        assert 'ROS_DOMAIN_ID=183' in source
        ast.parse(source, str(EXPERIMENT_SCRIPT))
