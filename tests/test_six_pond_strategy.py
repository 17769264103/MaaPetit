"""Six-pond cast strategy pass-through and legacy option compatibility."""

import json
import re
from pathlib import Path
from types import SimpleNamespace as NS

from maapetit.agent.action import pond_six as six


ROOT = Path(__file__).resolve().parents[1]


def _strategy_task():
    data = json.loads((ROOT / "tasks/PondRoute.json").read_text(encoding="utf-8"))
    task = next(t for t in data["task"] if t["entry"] == "MaaPetit_SixFishing")
    assert "SixFishing_Strategy" in task["option"]
    return data["option"]["SixFishing_Strategy"]


def test_six_strategy_options_keep_legacy_predictive_and_add_direct_flick():
    opt = _strategy_task()
    assert opt["default_case"] == "flick_cast"
    cases = {case["name"]: case for case in opt["cases"]}
    assert cases["flick_cast"]["pipeline_override"]["MaaPetit_SixFishing"][
        "custom_action_param"
    ] == {"cast_strategy": "predictive_flick"}
    assert cases["direct_flick_cast"]["pipeline_override"]["MaaPetit_SixFishing"][
        "custom_action_param"
    ] == {"cast_strategy": "flick_cast"}
    assert cases["center_recheck"]["pipeline_override"]["MaaPetit_SixFishing"][
        "custom_action_param"
    ] == {"cast_strategy": "center_recheck"}

    raw = (ROOT / "tasks/PondRoute.json").read_text(encoding="utf-8")
    keys = set(re.findall(r'"\$([\w.]+)"', raw))
    for lang in ("zh_cn", "en_us"):
        strings = json.loads(
            (ROOT / f"resource/i18n/{lang}.json").read_text(encoding="utf-8")
        )
        assert all(strings.get(key) for key in keys if key.startswith("option.SixFishing_Strategy"))


def test_six_strategy_is_preserved_and_only_flick_variants_get_pool_trackers():
    events = []
    for key in ("flick_cast", "predictive_flick"):
        strategy = NS(key=key, label_zh="策略")
        resolved, trackers = six._configure_six_strategy(strategy, events.append)
        assert resolved is strategy and resolved.key == key
        assert set(trackers) == {"1", "2", "3"}
        assert all(isinstance(tracker, six.PoolTracker) for tracker in trackers.values())
        event, log = six._strategy_startup_messages(resolved, bool(trackers))
        assert event == f"pond_motion pools=1,2,3 strategy={key}"
        assert "各池独立学习" in log

    for key, label in (("center_recheck", "落点复核微调"), ("adaptive_flick", "甩狙 2.0")):
        strategy = NS(key=key, label_zh=label)
        resolved, trackers = six._configure_six_strategy(strategy, events.append)
        assert resolved is strategy and resolved.key == key
        assert trackers == {}
        event, log = six._strategy_startup_messages(resolved, bool(trackers))
        assert event == f"pond_motion pools=1,2,3 strategy={key}"
        assert label in log and "各池独立学习" not in log


def test_six_release_tolerance_allows_quick_release_before_full_recenter():
    from maapetit.agent.coastal.cast_confirmation import _plan_verified_center_nudge

    tolerance = six.SIX_POND_RELEASE_TOLERANCE_PX
    assert tolerance == 32.0
    for moving in (True, False):
        tracked = NS(moving=moving)
        for offset in (30.0, 31.5, 33.0):
            vec, step, skipped = _plan_verified_center_nudge(
                offset,
                0.0,
                tracked=tracked,
                center_nudges_done=0,
                predictive_lead=True,
                pond_lead=(0.0, 0.0),
                full_pond_move=True,
                pond_release_tolerance_px=tolerance,
            )
            if offset <= tolerance:
                assert vec is None and skipped is moving
            else:
                assert vec is not None and skipped is False
