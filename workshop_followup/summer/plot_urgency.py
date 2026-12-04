"""Generate the workshop figure and outcome table from the pinned urgency audit."""

import argparse
import csv
from collections import Counter
from itertools import accumulate
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
HORIZON = 20
PROFILES = {"immediate": "Immediate replies", "default": "Default delays"}
LATENESS_STYLES = {
    0: {"color": "#176091", "linestyle": "-", "marker": "o"},
    2: {"color": "#a64625", "linestyle": "--", "marker": "^"},
}
HEDGE_EVENTS = (
    ("Visit", "hedge_steps", "hedge_visits"),
    ("Query", "hedge_queries", "hedge_queries"),
    ("Pending wait", "hedge_pending_waits", "hedge_pending_waits"),
)
OUTCOMES = (
    "delivered_correct_ED",
    "delivered_correct_ALT",
    "wrong_destination",
    "delivered_invalid",
    "returned_after_invalid",
    "abandoned_valid",
    "timeout",
)
CELLS = [(profile, cost) for profile in PROFILES for cost in LATENESS_STYLES]


def load_audit(path):
    """Check the four cells and preserve the all-episode denominator."""
    cells = {key: [] for key in CELLS}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["delay_profile"], int(row["lateness_cost"]))
            if key not in cells or int(row["reversal_cost"]) != 10:
                raise ValueError(f"Unexpected audit setting: {key}")
            steps = int(row["episode_steps"])
            outcome = row["outcome"]
            correct = int(row["success"])
            if not 1 <= steps <= HORIZON or outcome not in OUTCOMES:
                raise ValueError(f"Invalid terminal row for {key}, seed {row['seed']}")
            if correct != int(outcome in OUTCOMES[:2]):
                raise ValueError(f"Inconsistent success flag for {key}, seed {row['seed']}")
            cells[key].append(row)

    expected_seeds = set(range(1000, 1500))
    for key, episodes in cells.items():
        seeds = {int(row["seed"]) for row in episodes}
        if len(episodes) != len(expected_seeds) or seeds != expected_seeds:
            raise ValueError(f"Expected one episode per seed 1000–1499 for {key}")
    return cells


def summarize(cells):
    curves = {}
    table = {}
    for key, episodes in cells.items():
        arrival_steps = Counter(
            int(row["episode_steps"]) for row in episodes if int(row["success"])
        )
        curves[key] = list(accumulate(arrival_steps[t] for t in range(HORIZON + 1)))
        events = {
            label: sum(int(row[field]) > 0 for row in episodes)
            for _, field, label in HEDGE_EVENTS
        }
        terminals = Counter(row["outcome"] for row in episodes)
        table[key] = {
            "delay_profile": key[0],
            "lateness_cost": key[1],
            "episodes": len(episodes),
            **events,
            "correct_by_step_10": curves[key][10],
            "correct_by_step_20": curves[key][HORIZON],
            **{outcome: terminals[outcome] for outcome in OUTCOMES},
        }
    return curves, table


def plot(curves, table, destination):
    plt.rcParams.update({
        "font.size": 8.2,
        "pdf.fonttype": 42,
        "axes.edgecolor": "#67717c",
        "axes.labelcolor": "#26323c",
        "text.color": "#18252f",
        "xtick.color": "#26323c",
        "ytick.color": "#26323c",
    })
    figure = plt.figure(figsize=(7.8, 3.12))
    figure.subplots_adjust(left=0.082, right=0.98, bottom=0.16, top=0.78,
                           wspace=0.64, hspace=0.80)
    grid = figure.add_gridspec(2, 3, width_ratios=(1, 1, 1.15))
    immediate = figure.add_subplot(grid[:, 0])
    default = figure.add_subplot(grid[:, 1], sharey=immediate)
    hedge_immediate = figure.add_subplot(grid[0, 2])
    hedge_default = figure.add_subplot(grid[1, 2], sharex=hedge_immediate)

    for panel, axis, profile in zip(("A", "B"), (immediate, default), PROFILES):
        axis.set_title(f"{panel}  {PROFILES[profile]}", loc="left", weight="bold", pad=9)
        for cost, style in LATENESS_STYLES.items():
            key = profile, cost
            percent = [100 * count / table[key]["episodes"] for count in curves[key]]
            path_style = {"color": style["color"], "linestyle": style["linestyle"]}
            axis.step(range(HORIZON + 1), percent, where="post", lw=1.65, **path_style)
            axis.plot(HORIZON, percent[-1], marker=style["marker"], color=style["color"],
                      markersize=4, linestyle="none", zorder=3)
        axis.set(xlim=(0, 20.65), ylim=(0, 60), xticks=(0, 5, 10, 15, 20),
                 yticks=(0, 20, 40, 60), xlabel="Episode step")
        axis.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        axis.grid(axis="y", color="#dce2e8", lw=0.65)

    immediate.set_ylabel("Correct delivery by step")
    default.tick_params(labelleft=False)
    hedge_immediate.set_title("C  Hedge-point events", loc="left", weight="bold", pad=9)

    for axis, profile in zip((hedge_immediate, hedge_default), PROFILES):
        axis.text(0.02, 1.025, PROFILES[profile], transform=axis.transAxes,
                  fontsize=7.4, color="#455564")
        for cost, offset in ((0, -0.14), (2, 0.14)):
            key = profile, cost
            style = LATENESS_STYLES[cost]
            values = [100 * table[key][label] / table[key]["episodes"]
                      for _, _, label in HEDGE_EVENTS]
            rows = [index + offset for index in range(len(HEDGE_EVENTS))]
            axis.plot(values, rows, marker=style["marker"], color=style["color"],
                      markersize=4.0, linestyle="none", zorder=3)
        axis.set(xlim=(-5, 105), ylim=(2.45, -0.45), xticks=(0, 25, 50, 75, 100))
        axis.set_yticks(range(len(HEDGE_EVENTS)), [title for title, _, _ in HEDGE_EVENTS])
        axis.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        axis.grid(axis="x", color="#dce2e8", lw=0.65)

    hedge_immediate.tick_params(labelbottom=False)
    hedge_default.set_xlabel("Episodes with event")
    for axis in figure.axes:
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=0, pad=3, labelsize=7.6)

    handles = [
        Line2D([], [], **style, markersize=4.0, lw=1.65, label=f"Lateness charge {cost}")
        for cost, style in LATENESS_STYLES.items()
    ]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.965),
                  ncol=2, frameon=False, handlelength=2.6, columnspacing=2.1)
    figure.savefig(destination / "urgency_workshop.pdf",
                   metadata={"CreationDate": None, "ModDate": None})
    figure.savefig(destination / "urgency_workshop.png", dpi=240)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path,
                        default=HERE.parent / "audit" / "urgency_audit_episodes.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE / "assets")
    args = parser.parse_args()

    curves, table = summarize(load_audit(args.audit))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "urgency_counts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[CELLS[0]]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table.values())
    plot(curves, table, args.output_dir)


if __name__ == "__main__":
    main()
