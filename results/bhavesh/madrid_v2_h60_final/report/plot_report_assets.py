"""Replot completed observations with type sized for the A4 report.

From the repository root:
python results/bhavesh/madrid_v2_h60_final/report/plot_report_assets.py .
No models are fitted and no observations are changed.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root))
from experiments.analysis_c_efficiency import pareto

out = root / "results/bhavesh/madrid_v2_h60_final"
assets = out / "report/assets"
assets.mkdir(parents=True, exist_ok=True)
cost = pd.read_csv(out / "efficiency.csv").sort_values("test_MAE")
scaling = pd.read_csv(out / "scaling.csv")
assert len(cost) == 14 and len(scaling) == 40
assert scaling["repeat"].eq(0).all()
aliases = {"HistGradientBoosting": "HistGB", "GradientBoosting": "GB",
           "RandomForest": "Random Forest", "DecisionTree": "Decision Tree",
           "PCA_RandomForest": "PCA + RF", "PCA_Ridge": "PCA + Ridge",
           "HistoricalAverage": "Historical avg", "SeasonalNaive_day": "Seasonal (day)",
           "SeasonalNaive_week": "Seasonal (week)"}
panels = [("train_time_s", "Training time (s; log)"),
          ("single_predict_ms", "Single-row prediction (ms; log)"),
          ("predict_ms_per_1000", "1,000-row prediction (ms; log)"),
          ("model_size_kb", "Serialized model (KiB; log)")]
with plt.rc_context({"font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11,
                     "ytick.labelsize": 11}):
    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    handles = []
    markers = ["o", "s", "^", "v", "D", "P", "X"]
    for panel_index, (ax, (metric, label)) in enumerate(zip(axes.flat, panels)):
        for index, (_, row) in enumerate(cost.iterrows()):
            point = ax.scatter(max(row[metric], 1e-6), row.test_MAE,
                               color=plt.get_cmap("tab20")(index), marker=markers[index % 7],
                               s=40, edgecolors="black", linewidths=0.3,
                               label=aliases.get(row.model, row.model), zorder=3)
            if panel_index == 0:
                handles.append(point)
        front = pareto(cost, metric)
        ax.plot(front[metric].clip(lower=1e-6), front.test_MAE, "--", color="black", alpha=0.65)
        ax.set(xscale="log", xlabel=label, ylabel="Frozen test MAE (veh/h)")
        ax.grid(alpha=0.15)
    handles.append(Line2D([], [], linestyle="--", color="black", label="Pareto front"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=11, frameon=False)
    fig.suptitle("Madrid | 60-minute forecast | 2-thread budget", fontsize=14)
    fig.tight_layout(rect=(0, 0.17, 1, 0.95))
    fig.savefig(assets / "analysis_c_cost_vs_error.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
    for name, points in scaling.groupby("model"):
        points = points.sort_values("n_train")
        assert len(points) == 5 and not points.n_train.duplicated().any()
        label = aliases.get(name, name)
        axes[0].plot(points.n_train, points.train_time_s, "o-", label=label)
        axes[1].plot(points.n_train, points.val_MAE, "o-", label=label)
    axes[0].set(yscale="log", ylabel="Fit time (s; one observation)")
    axes[1].set(ylabel="Validation MAE (veh/h)")
    for ax in axes:
        ax.set(xscale="log", xlabel="Nested training rows (log)")
        ax.set_xticks([12500, 25000, 50000, 100000, 200000],
                      labels=["12.5k", "25k", "50k", "100k", "200k"])
        ax.minorticks_off()
        ax.grid(alpha=0.15)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=11, frameon=False)
    fig.suptitle("Validation-only scaling | frozen parameters", fontsize=14)
    fig.tight_layout(rect=(0, 0.18, 1, 0.93))
    fig.savefig(assets / "analysis_c_scaling.png", dpi=200)
    plt.close(fig)
print("Report plots rendered from unchanged completed CSV observations.")
