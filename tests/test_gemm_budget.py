"""The overnight budget rule (D41): run the next recipe only if what is left exceeds 1.2 x its estimate."""

import importlib.util
import os

import pytest

_spec = importlib.util.spec_from_file_location(
    "run_gemm_budget", os.path.join(os.path.dirname(__file__), "..", "scripts", "run_gemm_budget.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


def test_projection_from_the_pilot():
    # D38: 1020 configs -> 231.5 + 21 = 252.5 min
    assert B.projection_h(1020) == pytest.approx(252.5 / 60)
    assert 8.0 < B.projection_h(2080) < 8.5


@pytest.mark.parametrize("elapsed, est, go", [
    (8.2, 8.3, True),     # 12.8 h left > 1.2 x 8.3 = 9.96: run
    (11.1, 8.3, False),   # 9.9 h left <= 9.96: stop
    (21.0, 0.1, False),   # nothing left
])
def test_decide(elapsed, est, go):
    run, remaining = B.decide(21.0, elapsed, est, 1.2)
    assert remaining == pytest.approx(21.0 - elapsed) and run == go


def test_estimate_uses_the_measured_rate_when_slower():
    proj = B.projection_h(2116)
    assert B.estimate_h(2116, []) == proj
    fast = [{"status": "done", "configs": 2080, "hours": 5.0}]
    slow = [{"status": "done", "configs": 2080, "hours": 10.0}]
    assert B.estimate_h(2116, fast) == proj                               # never below the projection
    assert B.estimate_h(2116, slow) == pytest.approx(10.0 / 2080 * 2116)  # measured rate wins
    assert B.estimate_h(2116, [{"status": "failed rc=1", "configs": 2080, "hours": 30.0}]) == proj


def test_estimate_scales_a_resumed_recipe_to_all_its_shapes():
    """D44: a recipe resumed with 2 of 52 shapes done measured 50/52 of its work."""
    part = [{"status": "done", "configs": 2080, "hours": 10.0, "shapes_total": 52, "shapes_timed": 50}]
    assert B.estimate_h(2080, part) == pytest.approx(10.0 * 52 / 50)
    none_timed = [{"status": "done", "configs": 2080, "hours": 0.01, "shapes_total": 52, "shapes_timed": 0}]
    assert B.estimate_h(2080, none_timed) == B.projection_h(2080)
