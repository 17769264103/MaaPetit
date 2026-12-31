"""Six-pond clipped-red reticle recovery checks."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np

from maapetit.agent.action import pond_calibration as calibration
from maapetit.agent.action import pond_six as six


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
