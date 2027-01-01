"""Startup must reject weak water-only pose matches before walking."""

from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from maapetit.agent.action import pond_six as six


def test_startup_stand_requires_corner_and_never_relabels_single_bank(monkeypatch):
    rt = Mock(stopped=False, frame_viewport=None)
    frame = np.zeros((720, 1280, 3), np.uint8)
    rt.capture.return_value = frame
    route = six.SixPatrol(rt, Path("."), {"laps": 0, "route_only": True})
    route.event = Mock()
    route.turn = Mock()
    route.capture = Mock(return_value=frame)
    route.verify = Mock(return_value=False)
    route.realign = Mock(return_value=True)
    route.recover_single = Mock(return_value=True)
    route.top = Mock()
    route.adapter.foreground.return_value = True
    route.adapter.generation = 1
    route.hold_generation = None
    monkeypatch.setattr(six, "pair_grid", lambda image: 0.0)

    with pytest.raises(six.Lost):
        route.stand("A3")

    assert route.verify.call_args_list
    assert all(
        call.kwargs.get("require_corner") is True
        for call in route.verify.call_args_list
    )
    route.recover_single.assert_not_called()
    route.realign.assert_not_called()


def test_running_pose_recovery_still_allows_weak_occluded_fallback():
    rt = Mock(stopped=False, frame_viewport=None)
    frame = np.zeros((720, 1280, 3), np.uint8)
    rt.capture.return_value = frame
    route = six.SixPatrol(rt, Path("."), {"laps": 0, "route_only": True})
    route.event = Mock()
    route.turn = Mock()
    route.capture = Mock(side_effect=[frame, frame, frame])
    route.hold_generation = 1
    route.adapter.foreground.return_value = True
    route.adapter.generation = 1
    route.verify = Mock(return_value=True)
    route.recover_single = Mock(return_value=False)
    route.keep_running = Mock()
    route.seed = route.trusted_leg = None
    route.ppd = 18.75
    rt.capture.return_value = frame
    # Advance uses Mock sleeps instantly; turn(0) and two verify frames pass.
    route.stand("A3")
    assert route.verify.call_args_list[0].kwargs == {"require_corner": False}


def test_double_landmark_accepts_pink_daylight_waterfall_but_single_does_not():
    frame = np.zeros((720, 1280, 3), np.uint8)
    # Pink/lilac waterfall: H~154, S~90, V~210 (real 11:10 calibration frame).
    frame[190:440, 588:628] = (200, 140, 210)
    assert six.landmark(six.ROUTE[0], frame) == 607
    # A single-pond station must not treat this pink divider as its own
    # horizontal-waterfall landmark (and single_view rejects this layout).
    assert six.landmark(six.ROUTE[1], frame) is None


def test_single_landmark_accepts_pink_daylight_foam_at_arrival():
    frame = np.zeros((720, 1280, 3), np.uint8)
    # Real a2 arrival frame (11:29:45): near-bank foam is lilac/pink
    # H~130, S~117, V~177, far too saturated for the old S<58 mask.
    frame[440:470, 290:540] = (177, 96, 124)
    mark = six.landmark(six.ROUTE[1], frame)
    assert mark is not None and 445 <= mark <= 460
    # The same horizontal stripe must not look like a double-pond divider.
    assert six.landmark(six.ROUTE[0], frame) is None


def test_single_verify_requires_single_pond_water_layout(monkeypatch):
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[440:470, 290:540] = (177, 96, 124)

    def route_with(mask):
        route = object.__new__(six.SixPatrol)
        route.seg = NS(
            segment=lambda image, refine_white_line_cv=False: NS(water_mask=mask)
        )
        route.rt = NS(six_debug=None, stopped=False)
        route.adapter = NS(generation=1)
        route.start_index = 0
        route.leg = 0
        route.verified = None
        route.trusted_leg = None
        route.hold_generation = None
        route.event = Mock()
        return route

    single = np.zeros((720, 1280), np.uint8)
    single[150:336, 220:670] = 1
    assert route_with(single).verify(six.ROUTE[1], frame) is True

    # An a1/b1 double-pond layout has water on the right as well: it must
    # never be accepted as the single bank a2/b2.
    double = single.copy()
    double[218:415, 854:982] = 1
    assert route_with(double).verify(six.ROUTE[1], frame) is False
