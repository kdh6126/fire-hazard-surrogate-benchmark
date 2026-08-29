"""Figures + proxy-vs-OpenSees comparison for the flood dataset."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, default=Path("building_flood_200"))
    ap.add_argument("--labeled-dir", type=Path, default=Path("building_flood_200_labeled"))
    ap.add_argument("--structural-json", type=Path,
                    default=Path("flood_structural_results/flood_structural_results.json"))
    ap.add_argument("--output-dir", type=Path, default=Path("flood_figures"))
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summ = json.load((args.labeled_dir / "flood_collapse_summary.json").open())
    struct = json.load(args.structural_json.open())["scenarios"]
    struct = {s["scenario_id"]: s for s in struct if "error" not in s}

    levels = ["normal", "damage", "high_risk"]

    # --- Fig 1: proxy vs OpenSees label confusion matrix ---
    mat = np.zeros((3, 3), dtype=int)
    for s in summ:
        sid = s["scenario_id"]
        if sid not in struct:
            continue
        pi = levels.index(s["risk_level"])
        si = levels.index(struct[sid]["structural_risk_level"])
        mat[pi, si] += 1
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(levels, rotation=20)
    ax.set_yticks(range(3)); ax.set_yticklabels(levels)
    ax.set_xlabel("OpenSees structural label")
    ax.set_ylabel("Proxy label")
    ax.set_title("Proxy vs real OpenSees damage label")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, mat[i, j], ha="center", va="center",
                    color="white" if mat[i, j] > mat.max() / 2 else "black")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_proxy_vs_opensees_confusion.png", dpi=130)
    plt.close(fig)

    # --- Fig 2: drift vs flotation scatter, colored by structural label ---
    colors = {"normal": "tab:green", "damage": "tab:orange", "high_risk": "tab:red"}
    fig, ax = plt.subplots(figsize=(6, 4.6))
    for lv in levels:
        xs = [s["max_interstory_drift_ratio"] for s in struct.values() if s["structural_risk_level"] == lv]
        ys = [s["flotation_ratio"] for s in struct.values() if s["structural_risk_level"] == lv]
        ax.scatter(xs, ys, s=22, c=colors[lv], label=lv, alpha=0.75)
    ax.axhline(0.9, ls="--", c="red", lw=0.8)
    ax.axhline(0.5, ls="--", c="orange", lw=0.8)
    ax.set_xlabel("Peak interstorey drift ratio (OpenSees)")
    ax.set_ylabel("Flotation ratio (buoyancy / self-weight)")
    ax.set_title("Flood structural response (n=%d)" % len(struct))
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_drift_vs_flotation.png", dpi=130)
    plt.close(fig)

    # --- Fig 3: peak inundation depth distribution by building class ---
    by_class = defaultdict(list)
    for s in summ:
        by_class[s["building_class"]].append(s["scenario_peak_inundation_m"])
    fig, ax = plt.subplots(figsize=(6, 4.2))
    order = ["elevated", "ground", "semi_basement"]
    ax.boxplot([by_class[c] for c in order], labels=order, showmeans=True)
    ax.set_ylabel("Peak inundation depth (m)")
    ax.set_title("Inundation depth by building class")
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_inundation_by_class.png", dpi=130)
    plt.close(fig)

    # --- Fig 4: label distribution bars (proxy vs opensees) ---
    pc = Counter(s["risk_level"] for s in summ)
    sc = Counter(s["structural_risk_level"] for s in struct.values())
    x = np.arange(3); w = 0.38
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.bar(x - w / 2, [pc[l] for l in levels], w, label="proxy", color="tab:gray")
    ax.bar(x + w / 2, [sc[l] for l in levels], w, label="OpenSees", color="tab:blue")
    ax.set_xticks(x); ax.set_xticklabels(levels)
    ax.set_ylabel("scenarios"); ax.set_title("Label distribution: proxy vs OpenSees")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_label_distribution.png", dpi=130)
    plt.close(fig)

    # --- text comparison report ---
    agree = sum(mat[i, i] for i in range(3))
    report = {
        "n_compared": int(mat.sum()),
        "agreement": int(agree),
        "agreement_rate": round(agree / max(mat.sum(), 1), 4),
        "proxy_distribution": dict(pc),
        "opensees_distribution": dict(sc),
        "confusion_rows_proxy_cols_opensees": mat.tolist(),
        "levels": levels,
    }
    (args.output_dir / "proxy_vs_opensees_report.json").write_text(json.dumps(report, indent=2))
    print("Figures written to", args.output_dir)
    print("Proxy vs OpenSees agreement: %d/%d (%.1f%%)" %
          (agree, mat.sum(), 100 * agree / max(mat.sum(), 1)))
    print("Proxy:", dict(pc))
    print("OpenSees:", dict(sc))


if __name__ == "__main__":
    main()
