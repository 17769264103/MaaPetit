"""Daytime glare recovery for the shared inland/six-pond reticle detector."""

from types import SimpleNamespace as NS

import cv2
import numpy as np

from maapetit.agent.coastal import reticle_detector as rd


def _templates():
    hit = np.zeros((36, 30), np.uint8)
    cv2.ellipse(hit, (15, 18), (9, 7), 0, 0, 360, 255, 2, cv2.LINE_AA)
    miss = np.zeros((36, 30), np.uint8)
    for start in range(0, 360, 40):
        cv2.ellipse(miss, (15, 18), (9, 7), 0, start, start + 24, 255, 2, cv2.LINE_AA)
    return hit, miss


def _frame(background, *, ring=True, glare=0, dashed=False):
    h, w = 720, 1280
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frame = np.zeros((h, w, 3), np.float32)
    frame[:] = np.array(background, np.float32)
    frame += (np.sin(xx / 23.0 + yy / 57.0) * 4 + np.sin(xx / 11.0 - yy / 31.0) * 3)[..., None]
    if glare:
        band = np.exp(-((yy - 330) / 95.0) ** 2) * (0.6 + 0.4 * np.sin(xx / 70.0))
        frame += (glare * band)[..., None]
    frame = np.clip(frame, 0, 250).astype(np.uint8)
    if ring:
        overlay = frame.copy()
        if dashed:
            for start in range(0, 360, 40):
                cv2.ellipse(
                    overlay, (640, 368), (60, 37), 0, start, start + 24,
                    (255, 255, 255), 4, cv2.LINE_AA,
                )
        else:
            cv2.ellipse(
                overlay, (640, 368), (60, 37), 0, 0, 360,
                (255, 255, 255), 4, cv2.LINE_AA,
            )
        frame = cv2.addWeighted(frame, 0.05, overlay, 0.95, 0)
    return frame


def _paste_template(frame, template, *, gain=0.85):
    h, w = template.shape
    x0, y0 = 640 - w // 2, 360 - h // 2
    part = frame[y0 : y0 + h, x0 : x0 + w].astype(np.float32)
    pattern = template.astype(np.float32) / 255.0
    for channel in range(3):
        part[..., channel] = np.clip(
            part[..., channel] + (255 - part[..., channel]) * pattern * gain, 0, 255
        )
    frame[y0 : y0 + h, x0 : x0 + w] = part.astype(np.uint8)
    return frame


def _vision(monkeypatch, *, classifier_label="none", classifier_confidence=0.99):
    hit, miss = _templates()
    vision = rd.CoastalVision(image_root=rd.RESOURCE / "__offline_synthetic__")
    vision._template_vertical_scale = 1.0
    vision._last_bobber_scale = None
    vision._bobber_templates = [
        ("hit", 1.0, np.ascontiguousarray(hit)),
        ("miss", 1.0, np.ascontiguousarray(miss)),
    ]
    vision._bobber_templates_half = [
        (
            "hit",
            1.0,
            np.ascontiguousarray(cv2.resize(hit, (15, 18), interpolation=cv2.INTER_AREA)),
        ),
        (
            "miss",
            1.0,
            np.ascontiguousarray(cv2.resize(miss, (15, 18), interpolation=cv2.INTER_AREA)),
        ),
    ]
    result = NS(
        label=classifier_label,
        confidence=classifier_confidence,
        probs=(classifier_confidence, 0.0, 0.0, 0.0),
    )

    class _Classifier:
        def classify(self, *args, **kwargs):
            return result

    monkeypatch.setattr(rd, "get_reticle_classifier", lambda: _Classifier())
    return vision, hit


def test_daylight_fallback_recovers_washed_out_ring_only_when_enabled(monkeypatch):
    vision, template = _vision(monkeypatch, classifier_label="none")
    solid = _paste_template(_frame((235, 232, 215), glare=12), template)
    dashed = _paste_template(
        _frame((235, 232, 215), glare=12, dashed=True), template
    )
    blank = _paste_template(
        _frame((235, 232, 215), glare=12, ring=False), template, gain=0.0
    )

    vision.pond_daylight_reticle_fallback = False
    assert vision.detect_cast_reticle(solid) is None

    vision.pond_daylight_reticle_fallback = True
    hit = vision.detect_cast_reticle(solid)
    assert hit is not None and hit.state == "hit"
    assert abs(hit.cx - 640) <= 2 and abs(hit.cy - 368) <= 3
    assert hit.coverage >= 0.9

    miss = vision.detect_cast_reticle(dashed)
    assert miss is not None and miss.state == "miss"
    assert abs(miss.cx - 640) <= 2 and miss.coverage >= 0.6

    assert vision.detect_cast_reticle(blank) is None


def test_night_frame_keeps_original_path_and_glare_gate_rejects_it(monkeypatch):
    vision, template = _vision(
        monkeypatch, classifier_label="solid", classifier_confidence=0.99
    )
    night = _paste_template(_frame((95, 55, 25)), template)
    vision.pond_daylight_reticle_fallback = True

    detected = vision.detect_cast_reticle(night)
    assert detected is not None and detected.state == "hit"
    hud = rd._cast_hud_mask(720, 1280)
    best = vision._match_bobber_daylight(night, hud)
    assert best is not None
    assert vision._is_daylight_glare_patch(night, best[2], best[3], best[1], 1.0) is False

    # Even if the crop classifier rejects a night ring, the daylight fallback
    # must not engage outside bright/low-saturation glare conditions.
    vision._refine_white_reticle = lambda *args, **kwargs: None
    vision.pond_daylight_reticle_fallback = False
    assert vision.detect_cast_reticle(night) is None
    vision.pond_daylight_reticle_fallback = True
    assert vision.detect_cast_reticle(night) is None


def test_coastal_detector_default_has_daylight_fallback_disabled():
    vision = rd.CoastalVision(image_root=rd.RESOURCE / "__offline_synthetic__")
    assert vision.pond_daylight_reticle_fallback is False
