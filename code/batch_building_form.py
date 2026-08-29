"""Batch-render building-shape (3D) GIFs for every scenario in a REAL dataset."""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import visualize_building_form as vbf


def _one(hazard, dataset_dir, scenario, out_dir, fps, max_frames):
    try:
        if hazard == "fire":
            vbf.render_fire(Path(dataset_dir), scenario, Path(out_dir), fps, max_frames)
        else:
            vbf.render_flood(Path(dataset_dir), scenario, Path(out_dir), fps, max_frames)
        return (scenario, True)
    except Exception as exc:
        return (scenario, f"{exc}"[:100])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hazard", choices=["fire", "flood"], required=True)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--max-frames", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    sub = "compartment_timeseries" if a.hazard == "fire" else "depth_timeseries"
    scenarios = sorted(p.stem for p in (a.dataset_dir / sub).glob("*.json"))
    if a.limit:
        scenarios = scenarios[: a.limit]
    n = len(scenarios)
    print(f"rendering {n} {a.hazard} building-form GIFs -> {a.out_dir} ({a.workers} workers)", flush=True)
    t0 = time.time(); done = 0; fail = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_one, a.hazard, str(a.dataset_dir), s, str(a.out_dir), a.fps, a.max_frames)
                for s in scenarios]
        for fut in as_completed(futs):
            sc, ok = fut.result(); done += 1
            if ok is not True:
                fail += 1
            if done % 50 == 0 or done == n:
                el = time.time() - t0
                print(f"  {done}/{n} ({fail} fail) {el:.0f}s ETA {(n-done)/(done/el):.0f}s", flush=True)
    print(f"DONE: {n-fail}/{n} in {time.time()-t0:.0f}s -> {a.out_dir}")


if __name__ == "__main__":
    main()
