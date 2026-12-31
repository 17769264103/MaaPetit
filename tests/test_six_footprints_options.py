"""Six-pond auto Loomi Footprints options and claim wiring checks."""

import json
import re
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

from maapetit.agent.action import pond_six as six

ROOT = Path(__file__).resolve().parents[1]


def test_six_task_wires_footprints_options_and_i18n():
    data = json.loads((ROOT / "tasks/PondRoute.json").read_text(encoding="utf-8"))
    task = next(t for t in data["task"] if t["entry"] == "MaaPetit_SixFishing")
    assert "SixFishing_AutoClaimFootprints" in task["option"]
    opt = data["option"]
    on = opt["SixFishing_AutoClaimFootprints"]
    assert on["type"] == "switch" and on["advanced"] is True and on["default_case"] == "No"
    cases = {c["name"]: c for c in on["cases"]}
    assert cases["Yes"]["option"] == ["SixFishing_AutoClaimFootprintsMode"]
    assert cases["Yes"]["pipeline_override"]["MaaPetit_SixFishing"]["custom_action_param"] == {"auto_claim_footprints": True}
    assert cases["No"]["pipeline_override"]["MaaPetit_SixFishing"]["custom_action_param"] == {"auto_claim_footprints": False}

    mode = opt["SixFishing_AutoClaimFootprintsMode"]
    mc = {c["name"]: c for c in mode["cases"]}
    assert mode["default_case"] == "realtime"
    assert mc["realtime"]["pipeline_override"]["MaaPetit_SixFishing"]["custom_action_param"] == {"auto_claim_footprints_mode": "realtime"}
    assert mc["scheduled"]["option"] == ["SixFishing_AutoClaimFootprintsTime"]
    assert mc["periodic"]["option"] == ["SixFishing_AutoClaimFootprintsInterval"]

    when = opt["SixFishing_AutoClaimFootprintsTime"]["inputs"][0]
    assert when["name"] == "time" and when["default"] == "05:50"
    assert opt["SixFishing_AutoClaimFootprintsTime"]["pipeline_override"]["MaaPetit_SixFishing"]["custom_action_param"] == {"auto_claim_footprints_time": "{time}"}
    every = {c["name"]: c for c in opt["SixFishing_AutoClaimFootprintsInterval"]["cases"]}
    assert every["hourly"]["pipeline_override"]["MaaPetit_SixFishing"]["custom_action_param"] == {"auto_claim_footprints_interval_minutes": 60}
    assert every["half_hourly"]["pipeline_override"]["MaaPetit_SixFishing"]["custom_action_param"] == {"auto_claim_footprints_interval_minutes": 30}

    raw = (ROOT / "tasks/PondRoute.json").read_text(encoding="utf-8")
    keys = set(re.findall(r'"\$([\w.]+)"', raw))
    for lang in ("zh_cn", "en_us"):
        strings = json.loads((ROOT / f"resource/i18n/{lang}.json").read_text(encoding="utf-8"))
        missing = sorted(k for k in keys if not strings.get(k))
        assert not missing, f"{lang} missing {missing[:5]}"


def test_six_footprints_claim_helpers(monkeypatch):
    fish = object.__new__(six.SixFishing)
    fish.rt = NS(stopped=False, capture=Mock(return_value=object()), sleep=Mock())
    fish.route = NS(hold_generation=1, top=Mock(), keep_running=Mock(), movement_keys=Mock(), pending_right=None)
    fish.adapter = Mock()
    fish.stats = NS(account_key="acct-1")
    fish.forget_target = Mock()
    fish.footprints = NS(is_scheduled_mode=False, is_periodic_mode=False, cooldown_until=0.0)
    fish.footprints_vision = NS(ready=True)
    claim = Mock(return_value=NS(triggered=True))
    monkeypatch.setattr(six.lake, "maybe_claim_hud_footprints", claim)

    assert fish._claim_footprints_if_due(startup=False) is True
    claim.assert_called_once()
    fish.route.top.assert_called_once()
    fish.route.keep_running.assert_called_once()
    fish.route.movement_keys.close.assert_called_once()
    fish.forget_target.assert_called_once()

    # Timed mode only checks at due windows after a catch.
    fish.footprints = NS(is_scheduled_mode=True, is_periodic_mode=False, cooldown_until=0.0)
    claim.reset_mock()
    monkeypatch.setattr(six.lake, "is_scheduled_footprints_claim_due", Mock(return_value=False))
    assert fish._claim_footprints_if_due(startup=False) is False
    claim.assert_not_called()
    # Startup always asks the shared routine; it decides due/badge itself.
    monkeypatch.setattr(six.lake, "is_scheduled_footprints_claim_due", Mock(return_value=True))
    assert fish._claim_footprints_if_due(startup=True) is True
    claim.assert_called_once()
