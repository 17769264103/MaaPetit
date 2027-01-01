"""Six-pond wall-corner unstick checks (no game window required)."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from maapetit.agent.action import pond_six as six


def make_route():
    rt = Mock(stopped=False, frame_viewport=None)
    rt.capture.return_value = np.full((720, 1280, 3), 200, np.uint8)
    route = six.SixPatrol(rt, Path("."), {"laps": 0, "route_only": True})
    route.event = Mock()
    return route


def test_corner_backout_releases_forward_and_holds_backward():
    route = make_route()
    route.adapter.generation = 1
    route.hold_generation = 1
    route.adapter.foreground.return_value = True
    route.check_motion = Mock()
    events = []

    class Stack:
        def close(self):
            events.append("release")

    class Keys:
        def wait(self, seconds, restore=False):
            events.append(("wait", seconds, restore))

    @contextmanager
    def pressed(keys):
        events.append(("press", tuple(keys)))
        try:
            yield Keys()
        finally:
            events.append(("unpress", tuple(keys)))

    route.movement_keys = Stack()
    route.rt.pressed_keys = pressed
    route.back_out_from_corner(0.4)
    assert events == [
        "release",
        ("press", ("backward",)),
        ("wait", 0.4, False),
        ("unpress", ("backward",)),
    ]
    route.rt.sleep.assert_called_once_with(six.CORNER_BACKOUT_SETTLE_S)


def test_advance_finishes_right_turn_before_reacquiring_forward(monkeypatch):
    route = make_route()
    frame = np.zeros((720, 1280, 3), np.uint8)
    route.last = frame
    route.hold_generation = 1
    route.adapter.generation = 1
    route.check_motion = Mock()
    events = []
    clock = [100.0]

    class Stack:
        def close(self):
            events.append("release_movement")

    route.movement_keys = Stack()
    route.finish_right = Mock(side_effect=lambda: events.append("finish_right"))
    route.keep_running = Mock(side_effect=lambda: events.append("keep_running"))
    route.ensure_sprint = Mock()
    route.capture = Mock(return_value=frame)
    route.verify = Mock(return_value=True)
    route.adapter.wait = Mock(
        side_effect=lambda *a, **k: clock.__setitem__(0, clock[0] + 0.5)
    )
    monkeypatch.setattr(six, "time", NS(monotonic=lambda: clock[0]))
    monkeypatch.setattr(six, "pair_grid", lambda image: 0.0)

    route.advance()

    assert events == ["release_movement", "finish_right", "keep_running"]
    assert route.leg == 1


def test_recover_crossing_backs_out_before_resuming_forward(monkeypatch):
    route = make_route()
    route.fishing_vision = Mock()
    route.hold_generation = 1
    route.adapter.generation = 1
    route.check_motion = Mock()
    route.capture = Mock(return_value=np.zeros((720, 1280, 3), np.uint8))
    events = []
    route.adapter.release = Mock(side_effect=lambda: events.append("release"))
    route.back_out_from_corner = Mock(side_effect=lambda *a, **k: events.append("backout"))
    route.keep_running = Mock(side_effect=lambda: events.append("keep_running"))
    monkeypatch.setattr(six.fv, "is_idle_hud", lambda vision, frame: True)
    monkeypatch.setattr(six, "pair_grid", lambda frame: 0.0)

    assert route.recover_crossing(np.zeros((720, 1280, 3), np.uint8), six.ROUTE[1])
    assert events == ["release", "backout", "keep_running"]


def test_advance_backs_out_when_forward_is_steady_at_wall(monkeypatch):
    route = make_route()
    frame = np.zeros((720, 1280, 3), np.uint8)
    route.last = frame
    route.hold_generation = 1
    route.adapter.generation = 1
    route.check_motion = Mock()
    events = []
    clock = [100.0]

    class Stack:
        def close(self):
            events.append("release_movement")

    route.movement_keys = Stack()
    route.finish_right = Mock(side_effect=lambda: events.append("finish_right"))
    route.keep_running = Mock(side_effect=lambda: events.append("keep_running"))
    route.ensure_sprint = Mock()
    route.capture = Mock(return_value=frame)
    route.verify = Mock(return_value=False)
    route.recover_crossing = Mock(return_value=False)
    route.back_out_from_corner = Mock(side_effect=lambda *a, **k: events.append("backout"))
    route.adapter.wait = Mock(
        side_effect=lambda *a, **k: clock.__setitem__(0, clock[0] + 0.5)
    )
    monkeypatch.setattr(six, "time", NS(monotonic=lambda: clock[0]))
    monkeypatch.setattr(six, "pair_grid", lambda image: 0.0)

    with pytest.raises(six.Lost):
        route.advance()

    assert events == [
        "release_movement",
        "finish_right",
        "keep_running",
        "backout",
        "keep_running",
    ]


def test_seek_backs_out_after_blocked_walk_before_turning(monkeypatch):
    route = make_route()
    route.adapter.buttons = set()
    route.adapter.generation = 1
    route.adapter.window_alive.return_value = True
    route.adapter.foreground.return_value = True
    recovery = six.SixRecovery(
        NS(route=route, visit_leg=None, count=NS(catches=0))
    )
    frame = route.rt.capture.return_value
    recovery.confirm = Mock(return_value=False)
    recovery.idle_frame = Mock(return_value=frame)
    recovery.walk_to_corner = Mock(return_value=False)
    route.top = Mock()
    route.burst = Mock()
    route.ppd = 18.75
    events = []
    route.back_out_from_corner = Mock(side_effect=lambda *a, **k: events.append("backout"))
    route.turn = Mock(side_effect=lambda deg: events.append(("turn", deg)))
    monkeypatch.setattr(six, "pair_grid", lambda image: 0.0)

    assert recovery.seek() is False
    recovery.walk_to_corner.assert_called_once()
    assert "backout" in events
    first_right_turn = events.index(("turn", 90))
    assert events.index("backout") < first_right_turn
    assert events.count(("turn", 90)) == 3


def test_advance_reenables_sprint_lost_mid_leg(monkeypatch):
    route = make_route()
    frame = np.zeros((720, 1280, 3), np.uint8)
    route.last = frame
    route.hold_generation = 1
    route.adapter.generation = 1
    route.check_motion = Mock()
    clock = [100.0]

    class Stack:
        def close(self):
            pass

    route.movement_keys = Stack()
    route.finish_right = Mock()
    route.keep_running = Mock()
    route.ensure_sprint = Mock()
    route.capture = Mock(return_value=frame)
    route.verify = Mock(side_effect=[False, False, True, True])
    route.adapter.wait = Mock(
        side_effect=lambda *a, **k: clock.__setitem__(0, clock[0] + 0.5)
    )
    route._sprint_hud_ok = True
    route._sprint_visible = Mock(side_effect=[True, False, False, True, True])
    route._tap_toggle_run = Mock()
    monkeypatch.setattr(six, "time", NS(monotonic=lambda: clock[0]))
    monkeypatch.setattr(six, "pair_grid", lambda image: 0.0)

    route.advance()

    assert route._tap_toggle_run.call_count == 1
    assert any("sprint_retry" in str(c) for c in route.event.call_args_list)
