"""Six-pond bite-wait and target-selection efficiency checks."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np

from maapetit.agent.action import pond_six as six


def test_six_bite_wait_keeps_dynamic_long_window():
    fishing = object.__new__(six.SixFishing)
    fishing.quality = "all"
    fishing.remaining = 1
    fishing.route = NS(params={"fast_aim": True})
    assert fishing.bite_limit(NS(is_gold=False)) == 14.0
    assert fishing.bite_limit(NS(is_gold=True)) == 20.0
    fishing.remaining = 2
    assert fishing.bite_limit(NS(is_gold=False)) == 20.0
    fishing.quality = "gold_priority"
    fishing.remaining = 1
    assert fishing.bite_limit(NS(is_gold=True)) == 20.0


def test_six_target_priority_prefers_stable_interior_fish(monkeypatch):
    fishing = object.__new__(six.SixFishing)
    fishing.pond = "A1"
    fishing.quality = "all"
    fishing.skip = []
    fishing.route = NS(station=six.ROUTE[1])
    monkeypatch.setattr(
        six.iv,
        "select_fish_shadows",
        lambda hits, *, target_quality: list(hits),
    )
    monkeypatch.setattr(six.iv, "_fish_has_pond_water", lambda fish, water: True)
    monkeypatch.setattr(six.lake, "task_time", NS(monotonic=lambda: 0.0))

    close = NS(cx=300, cy=350, dist_to_player=120.0, is_gold=False)
    interior = NS(cx=360, cy=250, dist_to_player=285.0, is_gold=False)
    far = NS(cx=520, cy=170, dist_to_player=420.0, is_gold=False)
    water = np.zeros((720, 1280), np.uint8)

    ranked = fishing.cast_candidates([close, far, interior], water)
    assert ranked == [interior, far, close]

    fishing.quality = "gold_priority"
    gold_close = NS(cx=310, cy=350, dist_to_player=130.0, is_gold=True)
    ranked = fishing.cast_candidates([close, interior, gold_close], water)
    assert ranked[0] is gold_close
