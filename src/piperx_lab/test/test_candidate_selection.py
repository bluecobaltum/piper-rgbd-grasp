"""Bounded candidate selection tests (no ROS).

Ranking order, near-duplicate removal (tip < 1 mm AND approach < 3 deg),
round-robin pose diversity over (azimuth, tilt, model) buckets, report
completeness, and boundary cases.
"""
import math

import numpy as np
import pytest

from piperx_lab.candidate_selection import (
    REASON_BUDGET_DIVERSITY,
    REASON_DUPLICATE_POSE,
    _pose_bucket,
    select_candidates,
)


def _candidate(ident, confidence=0.5, azimuth_deg=0.0, tilt_deg=0.0, model_id=None,
               tip=(0.4, 0.0, 0.0), score=None, distance=0.06):
    azimuth, tilt = math.radians(azimuth_deg), math.radians(tilt_deg)
    direction = [math.cos(azimuth) * math.cos(tilt),
                 math.sin(azimuth) * math.cos(tilt),
                 math.sin(tilt)]
    frame = np.eye(4)
    frame[:3, 3] = tip
    return {'id': ident, 'confidence': confidence,
            'score': confidence if score is None else score,
            'model_id': model_id, 'approach_direction': direction,
            'approach_distance_m': distance, 'T_base_tip': frame.tolist()}


def test_sixty_candidates_bounded_with_balanced_diversity():
    # 60 candidates over 8 azimuth sectors x 4 models, distinct tips, best
    # confidence first; the 40-candidate budget must hold and no azimuth
    # sector may monopolise the selection.
    candidates = [_candidate(i, confidence=0.9 - i * 0.005,
                             azimuth_deg=(i % 8) * 45.0, model_id=i % 4,
                             tip=(0.4 + 0.002 * i, 0.0, 0.0))
                  for i in range(60)]
    selected, report = select_candidates(candidates)
    assert len(selected) == 40
    assert report['input_count'] == 60
    assert report['selected_count'] == 40
    assert report['rejected_by_reason'] == {REASON_BUDGET_DIVERSITY: 20}
    for record in report['dropped']:
        assert set(record) >= {'id', 'reason'}
        assert record['reason'] in (REASON_BUDGET_DIVERSITY, REASON_DUPLICATE_POSE)
    # Balanced round-robin: 8 sectors, max share well below a monopoly.
    sector_counts = {}
    for candidate in selected:
        sector = _pose_bucket(candidate['approach_direction'])[0]
        sector_counts[sector] = sector_counts.get(sector, 0) + 1
    assert max(sector_counts.values()) / len(selected) <= 0.2
    assert report['model_diversity'] == 4
    # Determinism: identical input, identical output.
    again = select_candidates(candidates)
    assert [c['id'] for c in again[0]] == [c['id'] for c in selected]
    assert again[1]['rejected_by_reason'] == report['rejected_by_reason']


def test_ranking_order_confidence_score_distance():
    # Distinct tips (> 1 mm apart) so nothing collapses into a duplicate.
    best = _candidate(0, confidence=0.8, score=0.5, distance=0.10, tip=(0.40, 0.0, 0.0))
    middle = _candidate(1, confidence=0.8, score=0.5, distance=0.04, tip=(0.41, 0.0, 0.0))
    low_confidence = _candidate(2, confidence=0.2, score=0.99, tip=(0.42, 0.0, 0.0))
    missing_confidence = _candidate(3, confidence=None, score=0.99, tip=(0.43, 0.0, 0.0))
    missing_all = _candidate(4, confidence=None, score=None, distance=None,
                             tip=(0.44, 0.0, 0.0))
    selected, _ = select_candidates([missing_all, missing_confidence,
                                     low_confidence, middle, best])
    # Confidence first; ties broken by score; the shorter approach distance
    # wins the final tie; missing fields count as 0.
    assert [c['id'] for c in selected] == [1, 0, 2, 3, 4]


def test_near_duplicate_pose_removed_keeps_best_ranked():
    high = _candidate(10, confidence=0.9, azimuth_deg=20.0, tip=(0.4, 0.0, 0.0))
    dup = _candidate(11, confidence=0.8, azimuth_deg=20.5, tip=(0.4, 0.0, 0.0))
    selected, report = select_candidates([dup, high])
    assert [c['id'] for c in selected] == [10]
    drops = {(r['id'], r['reason']) for r in report['dropped']}
    assert (11, REASON_DUPLICATE_POSE) in drops
    dup_record = next(r for r in report['dropped'] if r['id'] == 11)
    assert dup_record['duplicate_of'] == 10

    # 2 mm apart with the same direction: different grips, both kept.
    far_tip = _candidate(12, confidence=0.7, azimuth_deg=20.0, tip=(0.4, 0.002, 0.0))
    selected, _ = select_candidates([high, far_tip])
    assert [c['id'] for c in selected] == [10, 12]

    # Same tip but 4 deg apart: different approaches, both kept.
    rotated = _candidate(13, confidence=0.7, azimuth_deg=24.0, tip=(0.4, 0.0, 0.0))
    selected, _ = select_candidates([high, rotated])
    assert [c['id'] for c in selected] == [10, 13]


def test_diversity_prefers_new_buckets_over_rank():
    # A dominant high-confidence posture must not crowd out other sectors.
    dominant = [_candidate(i, confidence=0.9 - i * 0.01, azimuth_deg=0.0,
                           model_id=0, tip=(0.4, 0.0, 0.005 * i))
                for i in range(10)]
    other = [_candidate(100 + i, confidence=0.3, azimuth_deg=90.0 + 45.0 * i,
                        model_id=1, tip=(0.42 + 0.005 * i, 0.01, 0.0))
             for i in range(7)]
    selected, report = select_candidates(dominant + other, limit=8)
    assert len(selected) == 8
    sectors = {_pose_bucket(c['approach_direction'])[0] for c in selected}
    assert len(sectors) >= 5  # minority sectors survive the budget
    assert report['rejected_by_reason'][REASON_BUDGET_DIVERSITY] == 9


def test_empty_and_single_candidate_boundaries():
    selected, report = select_candidates([])
    assert selected == []
    assert report['input_count'] == 0
    assert report['selected_count'] == 0
    assert report['dropped'] == []
    single = _candidate(7, confidence=0.3)
    selected, report = select_candidates([single])
    assert [c['id'] for c in selected] == [7]
    assert report['dropped'] == []
    with pytest.raises(ValueError):
        select_candidates(['not a dict'])
    with pytest.raises(ValueError):
        select_candidates([single], limit=0)


def test_existing_rejections_merged_into_report():
    candidate = _candidate(1, confidence=0.6)
    earlier = [{'id': 99, 'reason': 'opening_exceeds_profile_limit',
                'profile': 'simulation_gazebo_tested'},
               {'id': 98, 'reason': 'real_opening_limit_unmeasured'}]
    _selected, report = select_candidates([candidate], existing_rejections=earlier)
    assert report['input_count'] == 1  # rejections are not re-counted as input
    assert report['rejected_by_reason'] == {
        'opening_exceeds_profile_limit': 1,
        'real_opening_limit_unmeasured': 1,
    }
    assert report['dropped'][:2] == earlier


def test_bucket_sectors_cover_full_sphere():
    # Exact sector boundaries and the poles land in well-defined buckets.
    assert _pose_bucket([1.0, 0.0, 0.0]) == (0, 2)
    assert _pose_bucket([math.cos(math.radians(45)), math.sin(math.radians(45)), 0.0])[0] == 1
    assert _pose_bucket([-1.0, 0.0, 0.0])[0] == 4
    assert _pose_bucket([math.cos(math.radians(225)), math.sin(math.radians(225)), 0.0])[0] == 5
    assert _pose_bucket([0.0, 0.0, 1.0]) == (0, 3)
    assert _pose_bucket([0.0, 0.0, -1.0]) == (0, 0)
    assert _pose_bucket(None) == ('na', 'na')


def test_preserves_distinct_standoff_and_wrist_roll():
    base = _candidate(1, tip=(0.4, 0.0, 0.0), distance=0.02)
    far = _candidate(2, tip=(0.4, 0.0, 0.0), distance=0.06)
    rotated = _candidate(3, tip=(0.4, 0.0, 0.0), distance=0.02)
    matrix = np.asarray(rotated['T_base_tip'])
    matrix[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    rotated['T_base_tip'] = matrix.tolist()
    selected, report = select_candidates([base, far, rotated])
    assert {item['id'] for item in selected} == {1, 2, 3}
    assert report['rejected_by_reason'].get(REASON_DUPLICATE_POSE, 0) == 0
