"""Figure for the scaling study.

Usage:
    python -m experiments.scaling.plot

Left: mean reward (95% CI) by policy and graph size.
Right: exact-planner setup time vs. visited states, one point per graph.
Reads results/scaling/{summary,graphs}.csv and writes results/scaling/scaling.png.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.scaling.run import OUT, read_csv

ORDER = ["belief_planner", "voi_myopic", "commitment_full", "periodic_3", "info_age_3",
         "never_query", "qmdp"]


def main():
    summary = read_csv(OUT / "summary.csv")
    graphs = [g for g in read_csv(OUT / "graphs.csv") if g["planner_states"]]
    sizes = sorted({int(r["graph_size"]) for r in summary})
    fig, (ax_r, ax_t) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")

    width = 0.8 / len(sizes)
    for i, size in enumerate(sizes):
        rows = {r["policy"]: r for r in summary if int(r["graph_size"]) == size}
        names = [p for p in ORDER if p in rows]
        x = [ORDER.index(p) + (i - (len(sizes) - 1) / 2) * width for p in names]
        mean = [float(rows[p]["mean_reward"]) for p in names]
        err = [[m - float(rows[p]["reward_ci_low"]) for p, m in zip(names, mean)],
               [float(rows[p]["reward_ci_high"]) - m for p, m in zip(names, mean)]]
        ax_r.bar(x, mean, width, yerr=err, capsize=2, label=f"{size} nodes")
    ax_r.axhline(0, color="#666", linewidth=0.8)
    ax_r.set_xticks(range(len(ORDER)), ORDER, rotation=35, ha="right")
    ax_r.set_ylabel("Mean reward (95% CI)")
    ax_r.set_title("Reward by policy and graph size")
    ax_r.legend(frameon=False)

    for size in sizes:
        sel = [g for g in graphs if int(g["graph_size"]) == size]
        ax_t.scatter([int(g["planner_states"]) / 1000 for g in sel],
                     [float(g["belief_planner_setup_ms"]) / 1000 for g in sel], s=18,
                     label=f"{size} nodes")
    ax_t.legend(frameon=False)
    ax_t.set_xlabel("Planner states visited (thousands)")
    ax_t.set_ylabel("Planner setup time (s)")
    ax_t.set_title("Exact planner cost (one point per graph)")
    fig.savefig(OUT / "scaling.png", dpi=180)
    print(f"wrote {OUT / 'scaling.png'}")


if __name__ == "__main__":
    main()
