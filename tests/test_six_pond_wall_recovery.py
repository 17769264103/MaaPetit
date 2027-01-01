"""Large-yaw trim and wall-corner recovery checks for six-pond patrol."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import numpy as np
import pytest

from maapetit.agent.action import pond_six as six


def _route():
    rt = Mock(stopped=False, frame_viewport=None)
    rt.capture.return_value = np.zeros((720, 1280, 3), np.uint8)
    route = six.SixPatrol(rt, Path("."), {"laps": 0, "route_only": True})
    route.event = Mock()
    return route


def test_recover_crossing_backs_out_while_hud_idle_even_with_large_yaw(monkeypatch):
    route = _route()
    route.fishing_vision = Mock()
    route.hold_generation = 1
    route.adapter.generation = 1
    route.check_motion = Mock()
    events = []
    route.adapter.release = Mock(side_effect=lambda: events.append("release"))
    route.back_out_from_corner = Mock(
        side_effect=lambda *a, **k: events.append(("backout", a, k))
    )
    route.keep_running = Mock(side_effect=lambda: events.append("keep_running"))
    monkeypatch.setattr(six.fv, "is_idle_hud", lambda vision, frame: True)
    # Old code required |yaw| <= 12 here and timed out instead of backing out.
    monkeypatch.setattr(six, "pair_grid", lambda frame: 27.0)

    assert route.recover_crossing(np.zeros((720, 1280, 3), np.uint8), six.ROUTE[1])
    assert events[0] == "release" and events[2] == "keep_running"
    assert events[1] == ("backout", (), {"strafe": 1})


def test_finish_right_restores_grid_heading_before_quarter_turn():
    route = _route()
    route.turn = Mock()
    route.pending_right = None
    route.finish_right()
    assert [call.args for call in route.turn.call_args_list] == [(90,)]


def test_corner_backout_supports_both_strafe_directions_for_every_corner():
    for strafe, key in ((1, "right"), (-1, "left")):
        route = _route()
        route.adapter.generation = 1
        route.hold_generation = 1
        route.check_motion = Mock()
        events = []

        class Stack:
            def close(self):
                events.append("release")

        class Keys:
            def wait(self, seconds, restore=False):
                events.append(("wait", seconds))

        @contextmanager
        def pressed(keys):
            events.append(("press", tuple(keys)))
            try:
                yield Keys()
            finally:
                events.append(("unpress", tuple(keys)))

        route.movement_keys = Stack()
        route.rt.pressed_keys = pressed
        route.back_out_from_corner(0.4, strafe=strafe)
        assert events == [
            "release",
            ("press", ("backward",)),
            ("wait", 0.4),
            ("unpress", ("backward",)),
            ("press", (key,)),
            ("wait", 0.20),
            ("unpress", (key,)),
        ]


def test_advance_trims_large_yaw_instead_of_spinning_until_timeout(monkeypatch):
    route = _route()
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
    route.verify = Mock(side_effect=[False, True, True])
    route.burst = Mock(side_effect=lambda dx: events.append(("burst", dx)))
    route.adapter.wait = Mock(
        side_effect=lambda *a, **k: clock.__setitem__(0, clock[0] + 0.5)
    )
    yaws = iter([20.0, 20.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(six, "time", NS(monotonic=lambda: clock[0]))
    monkeypatch.setattr(six, "pair_grid", lambda image: next(yaws, 0.0))

    route.advance()

    assert ("burst", round(20.0 * route.ppd)) in events
    assert any("trim target=" in str(c) for c in route.event.call_args_list)
    assert route.leg == 1


@pytest.mark.parametrize("start_index", [0, 1, 2, 3])
def test_advance_alternates_strafe_until_every_wall_corner_is_escaped(
    start_index, monkeypatch
):
    route = _route()
    route.start_index = start_index
    frame = np.zeros((720, 1280, 3), np.uint8)
    route.last = frame
    route.hold_generation = 1
    route.adapter.generation = 1
    route.check_motion = Mock()
    clock = [100.0]
    escaped = [False]
    seen_sides = []

    class Stack:
        def close(self):
            pass

    route.movement_keys = Stack()
    route.finish_right = Mock()
    route.keep_running = Mock()
    route.ensure_sprint = Mock()
    route.capture = Mock(return_value=frame)
    route.burst = Mock()
    route.verify = Mock(side_effect=lambda dest, img: escaped[0])

    def back_out(*, strafe=0):
        seen_sides.append(strafe)
        if strafe == -1:
            escaped[0] = True

    route.back_out_from_corner = Mock(side_effect=back_out)
    route.adapter.wait = Mock(
        side_effect=lambda *a, **k: clock.__setitem__(0, clock[0] + 0.10)
    )
    monkeypatch.setattr(six, "time", NS(monotonic=lambda: clock[0]))
    monkeypatch.setattr(six, "pair_grid", lambda image: 0.0)

    route.advance()

    assert seen_sides == [1, -1]
    assert route.leg == 1
