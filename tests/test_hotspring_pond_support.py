"""Ordinary pond fishing: hot-spring pink-water fallbacks."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np

from maapetit.agent import inland_fishing_vision as iv
from maapetit.agent.coastal import reticle_detector as rd


def _pink_frame():
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, :] = (190, 120, 225)  # BGR: pink/magenta hot-spring water
    return frame


def test_hotspring_pink_water_rejects_other_water_colors():
    water = np.ones((720, 1280), np.uint8)
    assert iv._is_hotspring_pink_water(_pink_frame(), water)
    for color in [(160, 150, 70), (70, 160, 220), (230, 230, 230), (30, 30, 30)]:
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[:, :] = color
        assert not iv._is_hotspring_pink_water(frame, water)


def test_ordinary_pond_pink_water_adds_contrast_fallback_pass(monkeypatch):
    detector = Mock()
    detector.detect.return_value = []
    monkeypatch.setattr(iv, "get_fish_detector", lambda: detector)
    monkeypatch.setattr(
        iv,
        "build_inland_exclusion_mask",
        lambda *args, **kwargs: np.zeros((720, 1280), np.uint8),
    )
    water = np.ones((720, 1280), np.uint8)
    assert iv.detect_inland_fish_shadows(
        _pink_frame(),
        water_mask=water,
        use_inland_seg=False,
        hotspring_pink_fallback=True,
    ) == []
    assert detector.detect.call_count == 2

    detector.reset_mock()
    iv.detect_inland_fish_shadows(
        _pink_frame(),
        water_mask=water,
        use_inland_seg=False,
        hotspring_pink_fallback=False,
    )
    assert detector.detect.call_count == 1


def test_ordinary_pond_pink_water_reticle_fallback(monkeypatch):
    classifier = Mock()
    classifier.classify.return_value = NS(label="none", confidence=0.99)
    monkeypatch.setattr(rd, "get_reticle_classifier", lambda: classifier)
    vision = object.__new__(rd.CoastalVision)
    vision._last_bobber_scale = None
    vision.hotspring_pink_reticle_fallback = True
    pink = _pink_frame()
    hit = NS(
        cx=640,
        cy=360,
        score=0.90,
        coverage=0.60,
        transitions=4,
        inner_bright=200,
    )
    assert vision._refine_white_reticle(pink, hit, 0.90, 1.0, 640, 360, 1.0) is hit

    dashed = vision._refine_white_reticle(pink, None, 0.84, 1.0, 640, 360, 1.0)
    assert dashed is not None and dashed.state == "miss"

    vision.hotspring_pink_reticle_fallback = False
    assert vision._refine_white_reticle(pink, hit, 0.90, 1.0, 640, 360, 1.0) is None
