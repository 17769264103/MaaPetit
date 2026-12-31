"""Six-pond hook-knock audio gate wiring checks."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

from maapetit.agent.action import pond_six as six
from maapetit.agent.action.pond_fishing import PondFishing


def test_six_knock_silence_is_five_seconds():
    assert six.KNOCK_SILENCE_SECONDS == 5.0


def test_pond_fishing_cast_passes_knock_gate(monkeypatch):
    gate = object()
    fishing = Mock()
    fishing.cast_setup.return_value = (Mock(), {})
    fishing.strategy = NS(
        key="predictive_flick",
        verify_fish_before_release=False,
        predictive_lead=True,
        direct_first_move=True,
    )
    fishing.quality = "all"
    fishing.auto_eat = True
    fishing.knock_gate = gate
    fishing.bite_limit.return_value = 14.0
    fishing.detect = lambda *a, **k: []
    fishing.segment = lambda *a, **k: None
    captured = {}
    monkeypatch.setattr(six.lake, "_fish_confirmed_target", lambda *a, **k: captured.update(k) or NS(status="caught", cancel_reason=""))

    PondFishing.cast(fishing, NS(cx=1, cy=2), NS(shape=(720, 1280, 3)))

    assert captured["knock_gate"] is gate
    assert captured["bite_timeout"] == 14.0


def test_six_recovery_starts_five_second_knock_gate_and_stops_monitor(monkeypatch):
    rt = Mock(stopped=False)
    adapter = Mock()
    adapter.generation = 1
    adapter.window_alive.return_value = True
    adapter.foreground.return_value = True
    route = Mock()
    route.rt = rt
    route.adapter = adapter
    route.recovery = None
    route.leg = 0
    route.log = Mock()
    route.event = Mock()
    route.run = Mock(return_value=True)
    fishing = Mock()
    fishing.route = route
    fishing.rt = rt
    fishing.adapter = adapter
    fishing.stop.check.return_value = None
    fishing.stop.timed_stop.return_value = None
    fishing.count = NS(catches=0, eats=0, stop_reason="", telemetry_stop_reason="")
    fishing.start_session = Mock()
    fishing.equip = Mock()
    fishing.check_hud = Mock()
    gate, monitor = object(), Mock()
    setup = Mock(return_value=(gate, monitor))
    monkeypatch.setattr(six.lake, "_setup_knock_gate", setup)
    monkeypatch.setattr(six, "EfficiencyMeter", lambda _fishing: Mock())

    recovery = six.SixRecovery(fishing)
    recovery.clear_popup = Mock()
    assert recovery.run() is True
    setup.assert_called_once_with(rt, 5.0)
    monitor.stop.assert_called_once()
    assert fishing.knock_gate is None
