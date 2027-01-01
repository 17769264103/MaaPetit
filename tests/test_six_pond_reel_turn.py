"""Six-pond must not pre-turn the camera during the catch animation."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np

from maapetit.agent.action import pond_six as six


def test_reel_depart_never_sends_early_camera_turns(monkeypatch):
    route = NS(
        burst=Mock(),
        event=Mock(),
        leg=0,
        station=NS(ponds=("A3", "A2")),
    )
    adapter = NS(
        buttons={0},
        generation=1,
        foreground=lambda: True,
    )
    session = NS(
        route=route,
        rt=NS(stopped=False),
        adapter=adapter,
        fv=NS(hooked_at=0.0, detect_red_line=lambda frame: None),
        dialog=NS(detect=lambda frame: None),
        pond="A2",
        stop=NS(policy=NS(effective_target_catches=0), timed_stop=lambda: None),
    )
    reel = six.SixReel(session)
    reel.landed = 100.0
    reel.sent = 0
    reel.goal = 90
    reel.depart = True
    monkeypatch.setattr(six.fv, "is_idle_hud", lambda vision, frame: False)
    monkeypatch.setattr(six.fv, "is_friend_catch_toast", lambda frame: False)
    monkeypatch.setattr(six.fv, "has_fishing_blocking_popup_cue", lambda frame: False)
    monkeypatch.setattr(six.time, "monotonic", lambda: 100.0)

    reel(np.zeros((720, 1280, 3), np.uint8))

    route.burst.assert_not_called()
    assert reel.finished is True
    assert reel.sent == 0
