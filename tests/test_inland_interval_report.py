"""Ordinary pond interval report option wiring checks."""

import json
from pathlib import Path

from maapetit.agent.action import inland_lake_fishing as ilf

ROOT = Path(__file__).resolve().parents[1]


def test_interval_report_settings_default_custom_off_and_invalid():
    assert ilf._interval_report_settings({}) == (True, 30, 1800.0)
    assert ilf._interval_report_settings({"interval_notify": False, "interval_minutes": 15}) == (False, 15, 900.0)
    assert ilf._interval_report_settings({"interval_notify": "false", "interval_minutes": "10"}) == (False, 10, 600.0)
    assert ilf._interval_report_settings({"interval_notify": True, "interval_minutes": "5"}) == (True, 5, 300.0)
    assert ilf._interval_report_settings({"interval_notify": True, "interval_minutes": "0"}) == (True, 30, 1800.0)
    assert ilf._interval_report_settings({"interval_notify": True, "interval_minutes": 9999}) == (True, 9999, 599940.0)


def test_inland_task_wires_interval_notify_switch_and_minutes():
    data = json.loads((ROOT / "tasks/Fishing.json").read_text(encoding="utf-8"))
    opt = data["option"]
    notify = opt["InlandLakeFishing_IntervalNotify"]
    assert notify["default_case"] == "Yes"
    cases = {c["name"]: c for c in notify["cases"]}
    assert cases["Yes"]["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"] == {"interval_notify": True}
    assert cases["No"]["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"] == {"interval_notify": False}
    minutes = opt["InlandLakeFishing_IntervalMinutes"]
    assert minutes["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"] == {"interval_minutes": "{minutes}"}
