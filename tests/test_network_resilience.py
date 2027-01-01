"""Overnight network reconnect resilience checks."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

from maapetit.agent import network_recovery as nr

ROOT = Path(__file__).resolve().parents[1]


def test_six_pond_network_config_keeps_long_outage_patience():
    base = nr.NetworkReconnectConfig(
        enabled=True, max_retries=3, max_wait_seconds=90.0, window_seconds=600.0
    )
    cfg = nr.six_pond_network_config(base)
    assert cfg.enabled is True
    assert cfg.max_retries == 100
    assert cfg.max_wait_seconds == 43200.0
    assert cfg.window_seconds == 3600.0
    disabled = nr.NetworkReconnectConfig(enabled=False)
    assert nr.six_pond_network_config(disabled).enabled is False


def test_persistent_disconnect_dialog_reclicks_without_counting_new_outages(monkeypatch):
    clock = [0.0]
    clicks = []
    modal = NS(click_xy=(752, 454))
    monkeypatch.setattr(
        nr, "detect_network_disconnect_modal",
        lambda runtime, frame, require_visual_hint=False: modal if len(clicks) < 5 else None,
    )
    monkeypatch.setattr(nr, "_is_main_world_ready", lambda *a, **k: True)
    rt = NS(
        stopped=False,
        capture_vertical_scale=1.0,
        find_text=lambda *a, **k: None,
        log=lambda *a, **k: None,
        diagnostic=lambda *a, **k: None,
        sleep=lambda s: clock.__setitem__(0, clock[0] + max(0.0, s)),
        click=lambda x, y, **k: (clicks.append((x, y)), clock.__setitem__(0, clock[0] + 0.7))[0],
        capture=lambda: (clock.__setitem__(0, clock[0] + 0.5), object())[1],
    )
    guard = nr.NetworkReconnectGuard(
        nr.NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=90.0),
        now_fn=lambda: clock[0],
    )
    outcome = guard.check_and_recover(rt, object())
    assert isinstance(outcome, nr.NetworkRecovered)
    assert outcome.retries_in_window == 1
    assert len(clicks) == 5


def test_six_pond_pipeline_timeout_covers_overnight():
    data = json.loads((ROOT / "resource/pipeline/pond_route.json").read_text(encoding="utf-8"))
    assert data["MaaPetit_SixFishing"]["timeout"] >= 24 * 60 * 60 * 1000
