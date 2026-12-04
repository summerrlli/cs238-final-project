"""Tests for combine_experiment_results.py, including --extra-csv."""

import csv
import json

import pytest

from experiments.run_baseline_sweep import DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, REVERSAL_COSTS
import experiments.combine_experiment_results as combine


def episode(profile, cost, seed, policy, reward):
    return {"delay_profile": profile, "reversal_cost": cost, "seed": seed, "policy": policy,
            "outcome": "delivered_correct_ED", "total_reward": float(reward), "travel_steps": 7,
            "query_count": 1, "reversals": 0, "success": 1, "incorrect_delivery": 0,
            "unnecessary_travel_after_invalid": 0, "episode_steps": 8, "decision_ms": 0.1}


def grid(policies, offset=0):
    return [episode(p, c, s, name, offset + i + s % 7)
            for p in DELAY_PROFILES for c in REVERSAL_COSTS for s in EVALUATION_SEEDS
            for i, name in enumerate(policies)]


def write(path, rows, fields=EPISODE_FIELDS):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def inputs(tmp_path):
    ablation = write(tmp_path / "ablation.csv", grid(["commitment_full", "commitment_no_term"], 10))
    baseline = write(tmp_path / "baseline.csv", grid(["never_query", "periodic_3", "info_age_3"]))
    return tmp_path, ["--ablation-csv", str(ablation), "--baseline-csv", str(baseline)]


def run(tmp_path, args):
    out = tmp_path / "out"
    combine.main(args + ["--out", str(out)])
    with (out / "paired_comparison.csv").open() as stream:
        return out, list(csv.DictReader(stream))


def test_without_extra_reports_only_the_original_comparators(inputs):
    tmp_path, args = inputs
    _, rows = run(tmp_path, args)
    assert {r["comparator"] for r in rows} == {"never_query", "periodic_3", "info_age_3",
                                               "commitment_no_term"}
    assert len(rows) == 9 * 4


def test_extra_csvs_add_comparators_in_order(inputs):
    tmp_path, args = inputs
    one = write(tmp_path / "one.csv", grid(["qmdp", "voi_myopic"], 5))
    two = write(tmp_path / "two.csv", grid(["commitment_v2_full"], 20))
    out, rows = run(tmp_path, args + ["--extra-csv", str(one), "--extra-csv", str(two)])
    meta = json.loads((out / "comparison_inputs.json").read_text())
    assert meta["comparators"] == ["never_query", "periodic_3", "info_age_3", "commitment_no_term",
                                   "qmdp", "voi_myopic", "commitment_v2_full"]
    assert set(meta["inputs"]) == {"ablation", "baseline", "extra_1", "extra_2"}
    assert len(rows) == 9 * 7
    # commitment_full is 10 + seed % 7 and qmdp is 5 + seed % 7, so the gap is always 5.
    qmdp = [r for r in rows if r["comparator"] == "qmdp"]
    assert all(float(r["reward_difference"]) == pytest.approx(5) for r in qmdp)
    assert all(float(r["reward_ci_low"]) == pytest.approx(5) == float(r["reward_ci_high"]) for r in qmdp)
    assert (out / "paired_comparison.png").exists() and (out / "comparison_tables.md").exists()


def test_extra_with_duplicate_key_is_rejected(inputs):
    tmp_path, args = inputs
    rows = grid(["qmdp"])
    extra = write(tmp_path / "dup.csv", rows + rows[:1])
    with pytest.raises(ValueError, match="duplicate"):
        run(tmp_path, args + ["--extra-csv", str(extra)])


def test_extra_with_missing_seed_is_rejected(inputs):
    tmp_path, args = inputs
    rows = [r for r in grid(["qmdp"]) if not (r["seed"] == 1499 and r["delay_profile"] == "fixed_3")]
    extra = write(tmp_path / "missing.csv", rows)
    with pytest.raises(ValueError, match="does not cover"):
        run(tmp_path, args + ["--extra-csv", str(extra)])


@pytest.mark.parametrize("name", ["periodic_3", "commitment_full", "commitment_no_term"])
def test_extra_reusing_an_existing_policy_name_is_rejected(inputs, name):
    tmp_path, args = inputs
    extra = write(tmp_path / "clash.csv", grid([name]))
    with pytest.raises(ValueError, match="already used"):
        run(tmp_path, args + ["--extra-csv", str(extra)])


def test_two_extras_with_the_same_policy_name_are_rejected(inputs):
    tmp_path, args = inputs
    one = write(tmp_path / "one.csv", grid(["qmdp"]))
    two = write(tmp_path / "two.csv", grid(["qmdp"]))
    with pytest.raises(ValueError, match="already used"):
        run(tmp_path, args + ["--extra-csv", str(one), "--extra-csv", str(two)])


def test_extra_with_wrong_header_is_rejected(inputs):
    tmp_path, args = inputs
    fields = [f for f in EPISODE_FIELDS if f != "decision_ms"]
    extra = write(tmp_path / "header.csv", grid(["qmdp"]), fields)
    with pytest.raises(ValueError, match="header"):
        run(tmp_path, args + ["--extra-csv", str(extra)])
