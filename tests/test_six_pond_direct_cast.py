"""Six-pond direct push: no pre-move and no hex micro-probe detours."""

from types import SimpleNamespace as NS

import numpy as np

from maapetit.agent.action import pond_six as six
from maapetit.agent.coastal import aim_state as state


def test_six_cast_inputs_skip_fixed_pre_move_and_only_keep_retry_recovery():
    route = NS(adapter=NS())
    cast_vision = object()
    normal = six._six_cast_inputs(route, "A1", cast_vision, fv=object(), missing_reticle=0)
    assert normal.pre_move is False
    assert normal.retry_vision is None

    retry = six._six_cast_inputs(route, "A2", cast_vision, fv="fv", missing_reticle=2)
    assert retry.pre_move is False
    assert retry.retry_vision == ("fv", cast_vision, 2)
    other_pond = six._six_cast_inputs(route, "A1", cast_vision, fv="fv", missing_reticle=2)
    assert other_pond.retry_vision is None


class _Servo:
    flick = True
    trial = None

    def approach_move(self, ret, x, y, dist, *, direct=False, center=False):
        return (7, 0)

    def probe_move(self, ret, phase):
        return (99, 99)

    def lead(self, target):
        return (0.0, 0.0)


class _Target:
    x = 640.0
    y = 360.0
    area = 200.0
    moving = False
    live_synced = True
    first_live_snap = False
    first_snap_miss_streak = 0

    def lead_offset(self, enabled=False):
        return (0.0, 0.0)


def _step(runtime, ret_state="miss"):
    phase = state._ApproachTarget(target=_Target(), clamped_streak=0)
    ret = NS(cx=640, cy=360, state=ret_state)
    evidence = NS(best_ring_diag=(0.0, 0, 0))
    return state._compute_steering_step(
        phase,
        ret,
        _Servo(),
        predictive_lead=False,
        evidence=evidence,
        runtime=runtime,
        direct_first_move=True,
    )


def test_six_direct_lock_never_starts_hex_micro_probe_at_target_centre():
    normal = _step(NS(log=lambda *a, **k: None, six_pond_direct_lock=False))
    assert isinstance(normal.phase, state._MicroProbing)
    direct = _step(NS(log=lambda *a, **k: None, six_pond_direct_lock=True))
    assert isinstance(direct.phase, state._ApproachTarget)
    assert direct.move == (7, 0)


def test_six_direct_lock_abandons_existing_micro_probe():
    probing = state._MicroProbing(
        target=_Target(), anchor=(640.0, 360.0), scale=1.0, step=1, stuck_steps=0
    )
    ret = NS(cx=640, cy=360, state="miss")
    out = state._compute_steering_step(
        probing,
        ret,
        _Servo(),
        predictive_lead=False,
        evidence=NS(best_ring_diag=(0.0, 0, 0)),
        runtime=NS(log=lambda *a, **k: None, six_pond_direct_lock=True),
        direct_first_move=True,
    )
    assert isinstance(out.phase, state._ApproachTarget)
    assert out.move == (7, 0)
