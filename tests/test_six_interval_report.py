"""Six-pond customizable interval report checks."""

import json
import re
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

from maapetit.agent.action import pond_six as six

ROOT = Path(__file__).resolve().parents[1]


def test_six_meter_custom_interval_message_and_switch(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(six, "time", NS(monotonic=lambda: now[0]))
    fishing = NS(
        route=NS(params={"interval_notify": True, "interval_minutes": "5"}, event=Mock()),
        rt=NS(stopped=False, log=Mock()),
        count=NS(casts=4, catches=3),
    )
    meter = six.EfficiencyMeter(fishing)
    assert meter.enabled is True and meter.minutes == 5 and meter.PERIOD == 300.0
    meter.record("A2", 2, 1)
    now[0] = 299.0
    meter.report()
    fishing.rt.log.assert_not_called()
    now[0] = 300.0
    meter.report()
    meter.report()
    fishing.rt.log.assert_called_once()
    message = fishing.rt.log.call_args.args[0]
    assert message.startswith("【六池5分钟汇报】")
    assert "累计抛竿 4 次" in message and "钓获 3 条" in message and "近5分钟" in message
    assert "2池 50.0%" in message

    disabled = NS(
        route=NS(params={"interval_notify": False, "interval_minutes": "5"}, event=Mock()),
        rt=NS(stopped=False, log=Mock()),
        count=NS(casts=1, catches=1),
    )
    quiet = six.EfficiencyMeter(disabled)
    now[0] = 5000.0
    quiet.report()
    disabled.rt.log.assert_not_called()


def test_six_task_wires_interval_notify_switch_minutes_and_i18n():
    task = json.loads((ROOT / "tasks/PondRoute.json").read_text(encoding="utf-8"))
    fishing_task = next(t for t in task["task"] if t["entry"] == "MaaPetit_SixFishing")
    assert "SixFishing_IntervalNotify" in fishing_task["option"]
    opt = task["option"]
    notify = opt["SixFishing_IntervalNotify"]
    assert notify["advanced"] is True and notify["default_case"] == "Yes"
    cases = {c["name"]: c for c in notify["cases"]}
    assert cases["Yes"]["option"] == ["SixFishing_IntervalMinutes"]
    assert cases["Yes"]["pipeline_override"]["MaaPetit_SixFishing"]["custom_action_param"] == {"interval_notify": True}
    assert cases["No"]["pipeline_override"]["MaaPetit_SixFishing"]["custom_action_param"] == {"interval_notify": False}
    minutes = opt["SixFishing_IntervalMinutes"]
    assert minutes["inputs"][0]["name"] == "minutes" and minutes["inputs"][0]["default"] == "30"
    assert minutes["inputs"][0]["verify"] == "^[1-9][0-9]{0,3}$"
    assert minutes["pipeline_override"]["MaaPetit_SixFishing"]["custom_action_param"] == {"interval_minutes": "{minutes}"}
    for lang in ("zh_cn", "en_us"):
        strings = json.loads((ROOT / f"resource/i18n/{lang}.json").read_text(encoding="utf-8"))
        assert all(strings[k] for k in re.findall(r'"\$([\w.]+)"', (ROOT / "tasks/PondRoute.json").read_text(encoding="utf-8")))
