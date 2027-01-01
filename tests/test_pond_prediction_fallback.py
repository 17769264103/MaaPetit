"""Unregistered zoom may carry an already measured, unambiguous target velocity."""

from dataclasses import replace
from types import SimpleNamespace as NS

import cv2
import numpy as np

from maapetit.agent import coastal_vision as cv
from maapetit.agent.flick_calibration import FlickModel, FlickObservation, PondMotion
from maapetit.agent.pond_response import PondResponse


def _frame():
    rng = np.random.default_rng(25)
    return cv2.GaussianBlur(
        rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8), (7, 7), 0
    )


def _fish(cx, cy=340):
    return cv.FishShadow(
        cx=cx,
        cy=cy,
        box=(cx - 20, cy - 15, 40, 30),
        area_px=180,
        dist_to_player=400,
        is_gold=False,
        peak_contrast=80.0,
        lead_water=np.ones((720, 1280), dtype=np.uint8),
    )


def test_unregistered_zoom_uses_measured_velocity_without_stale_source_anchor():
    frame = _frame()
    history = cv.CoastalAdaptiveTracker().start_pond_patrol()
    history.observe(frame, [_fish(680)], 0.0)
    history.observe(frame, [_fish(700)], 0.25)
    initial = _fish(700)
    live = _fish(610, 260)
    trial = FlickModel().snapshot()
    motion = trial.pond_motion = PondMotion(device=PondResponse())
    motion.last = FlickObservation(1, 0.5, 1, (500, 340), (700, 340), "miss", True)

    result = history.handoff(
        trial, np.zeros_like(frame), [live], initial, live, 0.5, 52, snap_radius=210
    )
    assert "沿用巡逻方向" in result
    assert motion.ahead[0] > 0

    # A conflicting nearby neighbour still blocks the unregistered fallback.
    other = replace(live, cx=820)
    trial2 = FlickModel().snapshot()
    motion2 = trial2.pond_motion = PondMotion(device=PondResponse())
    motion2.last = FlickObservation(1, 0.5, 1, (500, 340), (700, 340), "miss", True)
    result = history.handoff(
        trial2,
        np.zeros_like(frame),
        [live, other],
        initial,
        live,
        0.5,
        52,
        snap_radius=210,
    )
    assert result == "镜头位移无法确认"
    assert motion2.ahead == (0.0, 0.0)
