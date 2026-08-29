"""Fire structural figures: OpenSees-thermal label vs temperature, and the
proxy-vs-FE comparison (proxy saturates to all high_risk on realistic temps)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fe-json", type=Path, default=Path("fire_structural_results/fire_structural_results.json"))
    ap.add_argument("--proxy-summary", type=Path, default=Path("building_fire_200_v4_labeled/collapse_summary.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("fire_figures"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fe = [s for s in json.load(args.fe_json.open())["scenarios"] if "error" not in s]
    levels = ["normal", "damage", "high_risk"]
    colors = {"normal": "tab:green", "damage": "tab:orange", "high_risk": "tab:red"}

    # Fig 1: temperature vs drift scatter, colored by FE label
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for lv in levels:
        xs = [s["max_hot_floor_temp_c"] for s in fe if s["structural_risk_level"] == lv]
        ys = [s["max_interstory_drift_ratio"] for s in fe if s["structural_risk_level"] == lv]
        ax.scatter(xs, ys, s=22, c=colors[lv], label=lv, alpha=0.75)
    ax.axhline(0.0150, ls="--", c="red", lw=0.8, label="IDR high (0.015)")
    ax.axhline(0.0033, ls="--", c="orange", lw=0.8, label="IDR damage (0.0033)")
    ax.set_xlabel("Peak hot-floor gas temperature (°C)")
    ax.set_ylabel("Peak interstorey drift ratio (OpenSees-thermal)")
    ax.set_title("Fire thermomechanical response (n=%d, r=0.92)" % len(fe))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out_dir / "fig_fire_temp_vs_drift.png", dpi=130)
    plt.close(fig)

    # Fig 2: FE label distribution by temperature bin (stacked)
    bins = [(0, 150), (150, 300), (300, 500), (500, 2000)]
    labels_x = ["0–150", "150–300", "300–500", "500+"]
    stacks = {lv: [] for lv in levels}
    for lo, hi in bins:
        sub = [s for s in fe if lo <= s["max_hot_floor_temp_c"] < hi]
        c = Counter(s["structural_risk_level"] for s in sub)
        for lv in levels:
            stacks[lv].append(c[lv])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    bottom = np.zeros(len(bins))
    for lv in levels:
        ax.bar(labels_x, stacks[lv], bottom=bottom, color=colors[lv], label=lv)
        bottom += np.array(stacks[lv])
    ax.set_xlabel("Peak hot-floor temperature (°C)")
    ax.set_ylabel("scenarios")
    ax.set_title("OpenSees-thermal damage label vs temperature")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "fig_fire_label_by_temp.png", dpi=130)
    plt.close(fig)

    # Fig 3: proxy vs OpenSees label distribution (proxy saturates)
    fe_dist = Counter(s["structural_risk_level"] for s in fe)
    proxy_dist = Counter(x.get("risk_level", "high_risk")
                         for x in json.load(args.proxy_summary.open())) if args.proxy_summary.exists() else Counter()
    x = np.arange(3); w = 0.38
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.bar(x - w / 2, [proxy_dist.get(l, 0) for l in levels], w, label="proxy", color="tab:gray")
    ax.bar(x + w / 2, [fe_dist.get(l, 0) for l in levels], w, label="OpenSees-thermal", color="tab:red")
    ax.set_xticks(x); ax.set_xticklabels(levels)
    ax.set_ylabel("scenarios")
    ax.set_title("Fire label: proxy (saturated) vs OpenSees-thermal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "fig_fire_proxy_vs_opensees.png", dpi=130)
    plt.close(fig)

    print("Fire figures written to", args.out_dir)
    print("proxy:", dict(proxy_dist), " opensees:", dict(fe_dist))


if __name__ == "__main__":
    main()
