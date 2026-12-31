"""Six-pond clipped-red reticle recovery checks."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np

from maapetit.agent.action import pond_calibration as calibration
from maapetit.agent.action import pond_six as six
from maapetit.agent import cast_aim_entry as aim_entry
from maapetit.agent.coastal import reticle_detector as rd


def test_six_cast_vision_recovers_clipped_red_ring_after_first_detection(monkeypatch):
    hold = six.AimReadout()
    hold.first = "红圈(635,234)"
    hold.missing = 2
    native = Mock()
    native.detect_cast_reticle.return_value = None
    rt = NS(aim_readout=hold, pool_two_trace=None)
    vision = six.SixCastVision(native, Mock(), rt)
    recovered = NS(
        state="red", cx=640, cy=360, score=0.90, coverage=0.5, transitions=0, inner_bright=0
    )
    monkeypatch.setattr(six.fv, "is_idle_hud", lambda *a, **k: False)
    fallback = Mock(return_value=recovered)
    monkeypatch.setattr(calibration, "partial_red_reticle", fallback)
    frame = np.zeros((720, 1280, 3), np.uint8)

    assert vision.detect_cast_reticle(frame, horizontal_scale=1.0, vertical_scale=1.0) is recovered
    fallback.assert_called_once()
    assert hold.last.startswith("补识别红圈")


def test_six_cast_vision_counts_missing_after_first_detection(monkeypatch):
    hold = six.AimReadout()
    hold.first = "红圈(635,234)"
    hold.missing = 2
    native = Mock()
    native.detect_cast_reticle.return_value = None
    rt = NS(aim_readout=hold, pool_two_trace=None)
    vision = six.SixCastVision(native, Mock(), rt)
    monkeypatch.setattr(six.fv, "is_idle_hud", lambda *a, **k: False)
    monkeypatch.setattr(calibration, "partial_red_reticle", lambda *a: None)
    frame = np.zeros((720, 1280, 3), np.uint8)

    assert vision.detect_cast_reticle(frame, horizontal_scale=1.0, vertical_scale=1.0) is None
    assert hold.missing == 3
    assert hold.last is None


def test_six_cast_vision_keeps_partial_recovery_until_cancel_window(monkeypatch):
    hold = six.AimReadout()
    hold.first = "红圈(635,234)"
    hold.missing = 6
    native = Mock()
    native.detect_cast_reticle.return_value = None
    rt = NS(aim_readout=hold, pool_two_trace=None)
    vision = six.SixCastVision(native, Mock(), rt)
    recovered = NS(
        state="red", cx=640, cy=360, score=0.90, coverage=0.5, transitions=0, inner_bright=0
    )
    monkeypatch.setattr(six.fv, "is_idle_hud", lambda *a, **k: False)
    fallback = Mock(return_value=recovered)
    monkeypatch.setattr(calibration, "partial_red_reticle", fallback)
    frame = np.zeros((720, 1280, 3), np.uint8)

    assert vision.detect_cast_reticle(frame, horizontal_scale=1.0, vertical_scale=1.0) is recovered
    fallback.assert_called_once()

    hold.missing = 8
    fallback.reset_mock()
    monkeypatch.setattr(calibration, "partial_red_reticle", lambda *a: None)
    assert vision.detect_cast_reticle(frame, horizontal_scale=1.0, vertical_scale=1.0) is None
    assert hold.missing == 9


def test_six_white_reticle_survives_confident_none_classifier(monkeypatch):
    classifier = Mock()
    classifier.classify.return_value = NS(label="none", confidence=0.99)
    monkeypatch.setattr(rd, "get_reticle_classifier", lambda: classifier)
    vision = object.__new__(rd.CoastalVision)
    vision._last_bobber_scale = None
    vision.hotspring_pink_reticle_fallback = False
    vision.six_pond_white_reticle_fallback = True
    frame = np.full((720, 1280, 3), 180, np.uint8)
    hit = NS(cx=640, cy=360, score=0.86, coverage=0.60, transitions=4, inner_bright=200)

    assert vision._refine_white_reticle(frame, hit, 0.86, 1.0, 640, 360, 1.0) is hit

    vision.six_pond_white_reticle_fallback = False
    assert vision._refine_white_reticle(frame, hit, 0.86, 1.0, 640, 360, 1.0) is None


def test_six_pond_missing_reticle_moves_up_at_late_streaks(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "maapetit.agent.navigation.controller.relative_camera",
        lambda controller, dx, dy, **kw: calls.append((dx, dy)),
    )
    frame = np.zeros((720, 1280, 3), np.uint8)
    rt = NS(stopped=False, controller=Mock(), six_pond_extra_unhide=True, sleep=Mock(), log=Mock())
    out = aim_entry._handle_missing_reticle(
        rt, frame, phase=NS(target=None), missing_ret_streak=4, settling=False,
        unhide_upward_on_miss=True, now_t=1.0, aim_started_at=0.0, timeout_s=4.5,
    )
    assert out.streak == 5 and out.exit_state is None
    assert calls == [(0, -240)]

    control = NS(stopped=False, controller=Mock(), sleep=Mock(), log=Mock())
    calls.clear()
    out = aim_entry._handle_missing_reticle(
        control, frame, phase=NS(target=None), missing_ret_streak=4, settling=False,
        unhide_upward_on_miss=True, now_t=1.0, aim_started_at=0.0, timeout_s=4.5,
    )
    assert out.streak == 5 and out.exit_state is None
    assert calls == []
