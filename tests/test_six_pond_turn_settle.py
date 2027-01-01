"""Six-pond camera turns must measure the eased camera instead of assuming it."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from maapetit.agent.action import pond_six as six
from maapetit.agent.action.pond_route import Lost, Patrol


class EasedPatrol(Patrol):
    grid_period = 90

    def __init__(self, response=0.55):
        self.ppd = 18.75
        self.scale_samples = 2
        self.response = response
        self.actual = 0.0
        self.pending = 0.0
        self.frame = np.zeros((4, 4, 3), np.uint8)
        self.events = []
        self.sleeps = []

    def yaw(self):
        return (-self.actual + 45.0) % 90.0 - 45.0

    def read(self):
        # The real game eases toward the requested yaw over several frames.
        self.actual += self.pending * self.response
        self.pending *= 1.0 - self.response
        return self.frame, self.yaw()

    def capture(self):
        self.actual += self.pending * 0.25
        self.pending *= 0.75
        return self.frame

    def _yaw(self, frame):
        return self.yaw()

    def burst(self, dx):
        self.pending += dx / self.ppd
        self.events.append(("burst", dx))

    def event(self, text, snapshot=None):
        self.events.append(("event", text))

    @property
    def rt(self):
        return NS(sleep=lambda seconds: self.sleeps.append(seconds))


def test_turn_waits_for_eased_camera_and_measures_real_rotation():
    patrol = EasedPatrol()
    Patrol.turn(patrol, 90)
    # Camera physically ends at the requested quarter turn, not halfway there.
    assert 89.0 <= patrol.actual <= 92.0
    assert abs(patrol.yaw()) <= 1.0
    # Several bounded steps, never one blind 1350px sweep.
    bursts = [dx for kind, dx in patrol.events if kind == "burst"]
    assert len(bursts) >= 2
    assert max(abs(dx) for dx in bursts) <= 810
    yaw_events = [t for kind, t in patrol.events if kind == "event" and t.startswith("yaw ")]
    assert yaw_events and "settled=" in yaw_events[0]


def test_turn_does_not_invent_rotation_when_camera_is_unresponsive():
    patrol = EasedPatrol(response=0.0)

    def burst(dx):
        patrol.events.append(("burst", dx))

    patrol.burst = burst
    with pytest.raises(Lost, match="水平镜头没有响应"):
        Patrol.turn(patrol, 90)
    assert patrol.actual == 0.0


def test_finish_right_refuses_to_walk_when_origin_view_stays_unchanged():
    route = NS(
        pending_right=None,
        station=six.ROUTE[0],
        turn=Mock(),
        capture=Mock(return_value=np.zeros((720, 1280, 3), np.uint8)),
        verify=Mock(return_value=True),
        event=Mock(),
    )
    original = six.pair_grid
    six.pair_grid = lambda frame: 0.0
    try:
        with pytest.raises(Lost, match="转向后视角未变化"):
            six.SixPatrol.finish_right(route)
    finally:
        six.pair_grid = original
    # turn(90) absorbs the aiming offset; one retry turn(90) before giving up.
    assert [c.args for c in route.turn.call_args_list] == [(90,), (90,)]
    assert any("turn_retry" in str(c) for c in route.event.call_args_list)
