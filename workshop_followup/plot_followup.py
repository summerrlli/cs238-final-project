"""Plot exact query advantages and the audited hedge behavior."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def make_plot(decisions, audit, destination):
    figure, (exact_axis, replay_axis) = plt.subplots(2, 1, figsize=(9.4, 8), layout="constrained")
    exact_axis.set_title("A. The action flip disappears with a single query available", loc="left", weight="bold")
    labels = ["Detour open · law A", "Detour open · law B", "Detour removed · law A", "Detour removed · law B"]
    positions = np.arange(len(labels))
    exact_axis.axvline(0, color="#555e69", lw=1, ls="--")
    for key, legend, marker, color, offset in (
        ("unrestricted", "Queries unrestricted", "s", "#2265a7", -0.12),
        ("one_query", "One query remaining", "o", "#9d491e", 0.12),
    ):
        values = [float(row["query_advantage"]) for row in decisions if row["budget"] == key]
        exact_axis.scatter(values, positions + offset, color=color, label=legend, marker=marker, s=51, zorder=3)
    exact_axis.set_yticks(positions, labels)
    exact_axis.invert_yaxis()
    exact_axis.set_xlim(-0.55, 0.155)
    exact_axis.grid(axis="x", alpha=0.22)
    exact_axis.set_xlabel("Expected reward of QUERY minus the best non-query action")
    exact_axis.legend(loc="center left", frameon=False, bbox_to_anchor=(1.0, 0.5))

    replay_axis.set_title("B. Urgency removes immediate-reply hedge queries", loc="left", weight="bold")
    audit_by_cell = {(row["delay_profile"], row["lateness_cost"]): row for row in audit}
    fields = ("hedge_query_share", "hedge_pending_wait_share")
    categories = [(profile, field) for profile in ("immediate", "default") for field in fields]
    positions = np.arange(len(categories))
    for cost, offset, color in (("0", -0.16, "#2265a7"), ("2", 0.16, "#9d491e")):
        values = [100 * float(audit_by_cell[(profile, cost)][field]) for profile, field in categories]
        bars = replay_axis.bar(positions + offset, values, width=0.31, color=color, label=f"Lateness charge {cost}")
        replay_axis.bar_label(bars, labels=[f"{value:g}%" for value in values], padding=3, fontsize=9)
    replay_axis.set_ylim(0, 117)
    replay_axis.set_xticks(positions, ["Immediate\nHedge query", "Immediate\nPending wait",
                                      "Default\nHedge query", "Default\nPending wait"])
    replay_axis.set_ylabel("Episodes with hedge action (%)")
    replay_axis.grid(axis="y", alpha=0.22)
    replay_axis.legend(loc="center left", frameon=False, bbox_to_anchor=(1.0, 0.5))
    for axis in (exact_axis, replay_axis):
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="both", length=0)
    figure.savefig(destination, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decisions", type=Path)
    parser.add_argument("urgency", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make_plot(read(args.decisions), read(args.urgency), args.output)


if __name__ == "__main__":
    main()
