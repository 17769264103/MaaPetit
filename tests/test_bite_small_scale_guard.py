"""Small bite-icon template guard against daytime golden-glint false positives."""

import numpy as np

from maapetit.agent import fishing_vision as fv


def _vision(scales):
    vision = object.__new__(fv.FishingVision)
    vision._bite_templates = [(scale, np.zeros((16, 16), np.uint8)) for scale in scales]
    return vision


def _patch_scores(monkeypatch, cc_score, sq_score):
    def fake_match(image, template, method):
        if method == fv.cv2.TM_CCOEFF_NORMED:
            return np.array([[cc_score]], np.float32)
        if method == fv.cv2.TM_SQDIFF_NORMED:
            return np.array([[1.0 - sq_score]], np.float32)
        raise AssertionError(method)

    monkeypatch.setattr(fv.cv2, "matchTemplate", fake_match)


def test_small_scale_weak_match_is_rejected(monkeypatch):
    _patch_scores(monkeypatch, cc_score=0.84, sq_score=0.80)
    vision = _vision((0.72,))
    sub = np.zeros((48, 48, 3), np.uint8)
    assert vision._match_bite_in_crop(sub, 100, 50, None) is None


def test_small_scale_strong_match_is_accepted(monkeypatch):
    _patch_scores(monkeypatch, cc_score=0.95, sq_score=0.90)
    vision = _vision((0.72,))
    sub = np.zeros((48, 48, 3), np.uint8)
    hit = vision._match_bite_in_crop(sub, 100, 50, None)
    assert hit is not None and hit.scale == 0.72 and hit.cc_score > 0.94


def test_regular_scale_keeps_original_thresholds(monkeypatch):
    _patch_scores(monkeypatch, cc_score=0.84, sq_score=0.80)
    vision = _vision((0.96,))
    sub = np.zeros((48, 48, 3), np.uint8)
    hit = vision._match_bite_in_crop(sub, 100, 50, None)
    assert hit is not None and hit.scale == 0.96
