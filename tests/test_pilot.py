"""Tests that the pilot is reproducible and paired. Run: python -m pytest -v"""

from cs238.simulator import make_scenario
from experiments import pilot


def test_pilot_is_reproducible(tmp_path):
    a = pilot.main(tmp_path / "a")
    b = pilot.main(tmp_path / "b")
    assert a == b
    for name in ("episodes.csv", "summary.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_saved_results_match_current_code(tmp_path):
    pilot.main(tmp_path)
    for name in ("episodes.csv", "summary.json"):
        assert (tmp_path / name).read_bytes() == (pilot.OUT / name).read_bytes(), \
            f"results/pilot/{name} is stale; rerun python -m experiments.pilot"


def test_pilot_is_paired_across_policies(tmp_path):
    rows = pilot.main(tmp_path)
    assert len(rows) == 20 * 3
    for seed in pilot.SEEDS:
        per_seed = [r for r in rows if r["seed"] == seed]
        assert {r["policy"] for r in per_seed} == {"never_query", "periodic_3", "info_age_3"}
        # Every policy saw the same request-change times.
        assert len({(r["t_first_RED"], r["t_first_INV"]) for r in per_seed}) == 1
        assert make_scenario(seed, pilot.HORIZON) == make_scenario(seed, pilot.HORIZON)
