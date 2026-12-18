"""Pure bundle-freshness predicates shared by perception paths. Zero ROS.

The perception service enforces a freshness contract on every RGB-D bundle
it answers with (image stamp vs ROS clock, camera/joint sync, camera/TF
lag). The predicates here are the single source of truth for those checks
so they can be unit-tested without a ROS environment and cannot drift
between callers.
"""
import math


def age_s(stamp_s, now_s):
    """Real age of a stamp against the reference clock (may be negative)."""
    return now_s - stamp_s


def future_stamp_reason(stamp_s, now_s, max_sync_error_s):
    """Reason string when the stamp lies in the future beyond the sync
    tolerance, else None."""
    if not _finite(stamp_s, now_s):
        return f'non-finite stamp/now ({stamp_s}, {now_s})'
    if stamp_s > now_s + max_sync_error_s:
        return f'future image stamp (+{stamp_s - now_s:.3f}s)'
    return None


def stale_reason(stamp_s, now_s, max_age_s):
    """Reason string when the stamp is older than ``max_age_s``, else None."""
    if not _finite(stamp_s, now_s):
        return f'non-finite stamp/now ({stamp_s}, {now_s})'
    age = now_s - stamp_s
    if age > max_age_s:
        return f'stale image age {age:.3f}s > {max_age_s}s'
    return None


def bundle_age_ok(stamp_s, now_s, max_age_s, max_sync_error_s=0.0):
    """True iff the stamp is usable against the reference clock.

    Usable means: both values finite, not future-dated by more than
    ``max_sync_error_s`` (clock skew allowance), and not older than
    ``max_age_s``. Exactly ``max_age_s`` old is still usable.
    """
    if not _finite(stamp_s, now_s):
        return False
    if stamp_s > now_s + max_sync_error_s:
        return False
    return (now_s - stamp_s) <= max_age_s


def pair_sync_error_reason(stamp_a_s, stamp_b_s, max_sync_error_s):
    """Reason string when two stamps disagree by more than the tolerance,
    else None (used for camera/joint and camera/TF pairing)."""
    if not _finite(stamp_a_s, stamp_b_s):
        return f'non-finite stamps ({stamp_a_s}, {stamp_b_s})'
    error = abs(stamp_a_s - stamp_b_s)
    if error > max_sync_error_s:
        return f'sync error {error:.3f}s > {max_sync_error_s}s'
    return None


def _finite(*values):
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
