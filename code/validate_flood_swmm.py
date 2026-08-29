"""Validate the reduced flood model against the real EPA-SWMM engine.

For each scenario this runs the generated SWMM .inp through pyswmm, integrates
the subcatchment runoff into a total runoff depth (mm over the catchment), and
compares it against the reduced model's SCS-CN cumulative runoff.  This is the
flood analogue of the CFAST/FDS validation already done for the fire model.

Outputs a JSON report (and optional scatter figure) summarizing agreement.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from pyswmm import Simulation, Subcatchments


def reduced_total_runoff_mm(scenario_csv: Path) -> float:
    """Final cumulative SCS-CN runoff depth (mm) from the reduced model CSV."""
    rows = list(csv.DictReader(scenario_csv.open()))
    return max(float(r["cum_runoff_mm"]) for r in rows) if rows else 0.0


def swmm_total_runoff_mm(inp: Path, catchment_area_m2: float) -> tuple[float, float]:
    """Run SWMM, return (total runoff depth mm over catchment, peak runoff CMS)."""
    total_vol_m3 = 0.0
    peak_cms = 0.0
    with Simulation(str(inp)) as sim:
        sub = Subcatchments(sim)["S1"]
        prev_t = None
        for _ in sim:
            now = sim.current_time
            if prev_t is not None:
                dt_s = (now - prev_t).total_seconds()
                q = sub.runoff  # CMS
                total_vol_m3 += q * dt_s
                peak_cms = max(peak_cms, q)
            prev_t = now
    runoff_mm = total_vol_m3 / catchment_area_m2 * 1000.0
    return runoff_mm, peak_cms


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate reduced flood model vs real SWMM")
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("flood_swmm_validation"))
    ap.add_argument("--limit", type=int, default=0, help="limit number of scenarios (0=all)")
    ap.add_argument("--figure", action="store_true")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = {s["scenario_id"]: s for s in json.load((args.dataset_dir / "scenarios.json").open())}

    inp_files = sorted((args.dataset_dir / "swmm_inputs").glob("scenario_*.inp"))
    if args.limit:
        inp_files = inp_files[: args.limit]

    results = []
    for inp in inp_files:
        sid = inp.stem
        sc = scenarios[sid]
        csv_path = args.dataset_dir / "scenario_csv" / f"{sid}.csv"
        reduced_mm = reduced_total_runoff_mm(csv_path)
        try:
            swmm_mm, peak_cms = swmm_total_runoff_mm(inp, sc["catchment_area_m2"])
        except Exception as exc:  # keep going; record the failure
            results.append({"scenario_id": sid, "error": str(exc)})
            continue
        err = swmm_mm - reduced_mm
        rel = err / swmm_mm if swmm_mm > 1e-6 else 0.0
        results.append({
            "scenario_id": sid,
            "flood_type": sc["flood_type"],
            "return_period_yr": sc["return_period_yr"],
            "total_rainfall_mm": round(sc["total_rainfall_mm"], 3),
            "reduced_runoff_mm": round(reduced_mm, 4),
            "swmm_runoff_mm": round(swmm_mm, 4),
            "swmm_peak_runoff_cms": round(peak_cms, 5),
            "abs_error_mm": round(err, 4),
            "rel_error": round(rel, 4),
        })

    ok = [r for r in results if "error" not in r]
    if ok:
        rels = [abs(r["rel_error"]) for r in ok]
        errs = [abs(r["abs_error_mm"]) for r in ok]
        # Pearson correlation reduced vs swmm
        xs = [r["reduced_runoff_mm"] for r in ok]
        ys = [r["swmm_runoff_mm"] for r in ok]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
        sy = math.sqrt(sum((y - my) ** 2 for y in ys))
        pearson = cov / (sx * sy) if sx > 0 and sy > 0 else float("nan")
        stats = {
            "n_scenarios": len(ok),
            "mean_abs_error_mm": round(sum(errs) / len(errs), 4),
            "max_abs_error_mm": round(max(errs), 4),
            "mean_rel_error": round(sum(rels) / len(rels), 4),
            "max_rel_error": round(max(rels), 4),
            "pearson_r": round(pearson, 4),
        }
    else:
        stats = {"n_scenarios": 0}

    report = {"summary": stats, "scenarios": results}
    (args.output_dir / "flood_swmm_validation.json").write_text(json.dumps(report, indent=2))
    print("=== SWMM validation summary ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"Report: {args.output_dir / 'flood_swmm_validation.json'}")

    if args.figure and ok:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = [r["reduced_runoff_mm"] for r in ok]
        ys = [r["swmm_runoff_mm"] for r in ok]
        lim = max(max(xs), max(ys)) * 1.1
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(xs, ys, c="tab:blue", alpha=0.7)
        ax.plot([0, lim], [0, lim], "k--", lw=1, label="1:1")
        ax.set_xlabel("Reduced model runoff (mm)")
        ax.set_ylabel("SWMM runoff (mm)")
        ax.set_title(f"Flood runoff validation (r={stats['pearson_r']})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.output_dir / "fig_flood_swmm_runoff_scatter.png", dpi=130)
        print(f"Figure: {args.output_dir / 'fig_flood_swmm_runoff_scatter.png'}")


if __name__ == "__main__":
    main()
