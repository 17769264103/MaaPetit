"""Six-pond per-pool cast learning and moving-target recenter checks."""

from dataclasses import asdict
from types import SimpleNamespace as NS

import pytest

from maapetit.agent.action import pond_calibration as calibration
from maapetit.agent.action import pond_six as six
from maapetit.agent.coastal.cast_confirmation import _plan_verified_center_nudge
from maapetit.agent.flick_calibration import Axis, FlickModel


def _seed_model():
    x = Axis(
        weight=192.0, weight_sq=62.51399, az=0.68896, azz=0.01406,
        b=38.17714, bz=0.15037, residual_scale=0.01714,
        accepted_casts=1396, x_second=7.70456,
    )
    y = Axis(
        weight=162.15209, weight_sq=70.89279, az=15.63338, azz=1.87732,
        b=25.57088, bz=2.46453, residual_scale=0.01712, accepted_casts=1260,
    )
    return FlickModel(x, y)


def test_seed_prior_is_softened_without_changing_prediction():
    original = _seed_model()
    softened = calibration._soften_prior(original)

    assert softened.axes[0].weight == pytest.approx(calibration.PRIOR_WEIGHT)
    assert softened.axes[1].weight == pytest.approx(calibration.PRIOR_WEIGHT)
    for old, new, vertical in zip(original.axes, softened.axes, (False, True)):
        for z in (0.0, 0.25):
            assert new.predict(z)[0] == pytest.approx(old.predict(z)[0], rel=1e-9)
        assert new.accepted_casts == old.accepted_casts
        # Saved learned files must still pass the strict on-disk decoder.
        decoded = Axis.decode(asdict(new), vertical)
        assert decoded.weight == pytest.approx(new.weight)
    assert calibration.RATE == 1.0


def test_soften_prior_is_idempotent_until_weight_doubles():
    once = calibration._soften_prior(_seed_model())
    twice = calibration._soften_prior(once)
    assert twice.axes[0].weight == pytest.approx(once.axes[0].weight)
    assert twice.axes[1].weight == pytest.approx(once.axes[1].weight)


def test_six_pond_tolerance_recenters_once_before_release():
    moving = NS(moving=True)
    edge = (30.0, 0.0)
    # Stock 40 px tolerance releases a 30 px-off moving lock immediately.
    assert _plan_verified_center_nudge(
        *edge, tracked=moving, center_nudges_done=0, predictive_lead=True,
        pond_lead=(0.0, 0.0), full_pond_move=True,
    ) == (None, 0.0, True)
    # Six-pond's 24 px tolerance asks for one full-pond recenter instead.
    vec, step, skipped = _plan_verified_center_nudge(
        *edge, tracked=moving, center_nudges_done=0, predictive_lead=True,
        pond_lead=(0.0, 0.0), full_pond_move=True, pond_release_tolerance_px=24.0,
    )
    assert vec == pytest.approx((30.0, 0.0))
    assert step == 1.0 and skipped is False
    # Only one recenter is allowed; the next verified frame releases.
    assert _plan_verified_center_nudge(
        *edge, tracked=moving, center_nudges_done=1, predictive_lead=True,
        pond_lead=(0.0, 0.0), full_pond_move=True, pond_release_tolerance_px=24.0,
    ) == (None, 0.0, True)


def test_six_pond_tolerance_also_recenters_static_offcenter_lock():
    static = NS(moving=False)
    edge = (30.0, 0.0)
    assert _plan_verified_center_nudge(
        *edge, tracked=static, center_nudges_done=0, predictive_lead=True,
        pond_lead=(0.0, 0.0), full_pond_move=True,
    ) == (None, 0.0, False)
    vec, step, skipped = _plan_verified_center_nudge(
        *edge, tracked=static, center_nudges_done=0, predictive_lead=True,
        pond_lead=(0.0, 0.0), full_pond_move=True, pond_release_tolerance_px=24.0,
    )
    assert vec == pytest.approx((30.0, 0.0))
    assert step == 1.0 and skipped is False


def test_release_skip_zone_only_removes_failed_target():
    skip = [(400.0, 400.0, 999.0), (900.0, 250.0, 999.0)]
    assert six.release_skip_zone(skip, 410.0, 395.0) == 1
    assert skip == [(900.0, 250.0, 999.0)]
