"""Batch-render gradient-field GIFs for EVERY scenario in a dataset (parallel).

  python batch_visualize.py --hazard fire  --dataset-dir building_fire_300_v5_spread --out-dir viz_all/fire_spread
  python batch_visualize.py --hazard flood --dataset-dir building_flood_300          --out-dir viz_all/flood
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import visualize_hazard_fields as vh


def _one(hazard, dataset_dir, scenario, out_dir, fps, max_frames):
    try:
        if hazard == "fire":
            vh.render_fire(Path(dataset_dir), scenario, Path(out_dir), fps, max_frames)
        else:
            vh.render_flood(Path(dataset_dir), scenario, Path(out_dir), fps, max_frames)
        return (scenario, True, "")
    except Exception as exc:  # keep going on per-scenario failure
        return (scenario, False, str(exc)[:120])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hazard", choices=["fire", "flood"], required=True)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--max-frames", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = sorted(p.stem for p in (a.dataset_dir / "scenario_csv").glob("scenario_*.csv"))
    if a.limit:
        scenarios = scenarios[: a.limit]
    n = len(scenarios)
    print(f"rendering {n} {a.hazard} GIFs -> {a.out_dir}  ({a.workers} workers, {a.max_frames} frames)")

    t0 = time.time(); done = 0; fail = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_one, a.hazard, str(a.dataset_dir), s, str(a.out_dir), a.fps, a.max_frames)
                for s in scenarios]
        for fut in as_completed(futs):
            sc, ok, err = fut.result()
            done += 1
            if not ok:
                fail += 1
                print(f"  [FAIL] {sc}: {err}")
            if done % 20 == 0 or done == n:
                el = time.time() - t0
                rate = done / el
                eta = (n - done) / rate if rate > 0 else 0
                print(f"  {done}/{n} done ({fail} fail)  {el:.0f}s elapsed  ETA {eta:.0f}s")
    print(f"DONE: {n - fail}/{n} GIFs in {time.time()-t0:.0f}s -> {a.out_dir}")


if __name__ == "__main__":
    main()
