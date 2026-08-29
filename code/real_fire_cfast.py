"""REAL fire training data via CFAST (multi-compartment building zone model).

Generates a CFAST input deck for a whole building (floors x compartments,
connected by doorways horizontally and ceiling vents vertically), runs the real
CFAST engine, and parses per-compartment gas temperatures.  These REAL CFAST
temperatures are the ground-truth thermal field that drives the OpenSees
structural analysis (see couple step).  CFAST is fast (~1-2 s/case) so this is
the bulk engine for the 1000+ scenario training set; FDS is used for a
high-fidelity subset separately.

Pipeline:  scenario -> CFAST deck -> run cfast.exe -> *_compartments.csv
           -> per-(floor,compartment) Upper/Lower Layer Temperature time series

Validated CFAST deck idioms (this project, CFAST 7.7.x):
  - WALL vent (doorway):  COMP_IDS='A' 'B', BOTTOM/HEIGHT/WIDTH, FACE, OFFSET
  - CEILING vent (vertical): COMP_IDS='upper' 'lower' (UPPER FIRST), AREA, SHAPE
  - exterior window:      WALL vent COMP_IDS='A' 'OUTSIDE'
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

CFAST_EXE_WIN = r"C:\ubuntu\firemodels\cfast7\cfast.exe"


@dataclass
class FireScenario:
    scenario_id: str
    floors: int
    comps_per_floor: int          # compartments in a row per floor
    floor_area_m2: float
    floor_height_m: float
    opening_ratio: float
    fire_floor: int
    fire_comp: int
    hrr_peak_kw: float
    rise_time_s: float
    decay_time_s: float
    burn_plateau_s: float         # sustained fully-developed duration
    soot_yield: float
    sim_time_s: float


FIRE_TYPES = {  # (hrr_peak_kw, rise_s, plateau_s, decay_s)
    "smoldering": (400.0, 300.0, 300.0, 600.0),
    "office": (2500.0, 150.0, 600.0, 400.0),
    "fast_flame": (5000.0, 90.0, 500.0, 300.0),
}


def make_scenarios(count: int, seed: int, collapse: bool = False, start_id: int = 1) -> list[FireScenario]:
    """collapse=True biases parameters toward structural collapse: very high HRR,
    small sealed compartments (high temp), low fire floor with many floors above
    (high column axial demand), long sustained burn.
    start_id offsets scenario numbering (e.g. 1001) to append to an existing set."""
    random.seed(seed)
    out = []
    for i in range(start_id, start_id + count):
        if collapse:
            hrr_base = random.uniform(8000.0, 16000.0)        # severe fire load
            rise, plateau, decay = 80.0, random.uniform(600.0, 1000.0), 300.0
            floors = random.randint(6, 12)                     # many floors above
            comps = 2                                           # small compartments
            area = random.uniform(150.0, 400.0)                # small -> hot
            opening = random.uniform(0.03, 0.08)               # poorly vented -> heat retained
            fire_floor = random.randint(1, 2)                  # low -> max axial load above
            hrr = hrr_base
        else:
            ftype = random.choice(list(FIRE_TYPES))
            hrr, rise, plateau, decay = FIRE_TYPES[ftype]
            hrr = hrr * random.uniform(0.8, 1.3)
            floors = random.randint(2, 8)
            comps = random.choice([2, 3, 4])
            area = random.uniform(300.0, 1200.0)
            opening = random.uniform(0.04, 0.25)
            fire_floor = random.randint(1, floors)
            plateau = plateau * random.uniform(0.7, 1.3)
        decay_end = rise + plateau + decay
        out.append(FireScenario(
            scenario_id=f"fire_{i:04d}",
            floors=floors, comps_per_floor=comps,
            floor_area_m2=area,
            floor_height_m=random.uniform(2.8, 4.0),
            opening_ratio=opening,
            fire_floor=fire_floor,
            fire_comp=random.randint(1, comps),
            hrr_peak_kw=hrr, rise_time_s=rise, decay_time_s=decay,
            burn_plateau_s=plateau,
            soot_yield=random.uniform(0.01, 0.07),
            sim_time_s=max(1200.0, math.ceil((decay_end + 600) / 60) * 60),
        ))
    return out


def comp_id(f: int, c: int) -> str:
    return f"R{f}_{c}"


def render_building_deck(s: FireScenario) -> str:
    comp_area = s.floor_area_m2 / s.comps_per_floor
    w = math.sqrt(comp_area)
    d = comp_area / w
    h = s.floor_height_m
    L = []
    L.append(f"&HEAD VERSION = 7600, TITLE = '{s.scenario_id} building fire' /")
    L.append(f"&TIME SIMULATION = {s.sim_time_s:.0f} PRINT = 60 SPREADSHEET = 10 /")
    L.append(f"&INIT PRESSURE = 101325 RELATIVE_HUMIDITY = 50 INTERIOR_TEMPERATURE = 20 EXTERIOR_TEMPERATURE = 20 /")
    L.append("&MATL ID = 'CONC' MATERIAL = 'Concrete' CONDUCTIVITY = 1.75 DENSITY = 2200 "
             "SPECIFIC_HEAT = 1.0 THICKNESS = 0.15 EMISSIVITY = 0.94 /")
    # compartments
    for f in range(1, s.floors + 1):
        for c in range(1, s.comps_per_floor + 1):
            x0 = (c - 1) * w
            z0 = (f - 1) * h
            L.append(f"&COMP ID = '{comp_id(f,c)}' DEPTH = {d:.3f} HEIGHT = {h:.3f} WIDTH = {w:.3f} "
                     f"CEILING_MATL_ID = 'CONC' WALL_MATL_ID = 'CONC' FLOOR_MATL_ID = 'CONC' "
                     f"ORIGIN = {x0:.3f},0,{z0:.3f} /")
    # horizontal doorways (between adjacent comps on a floor)
    door_h = min(2.1, h * 0.7)
    for f in range(1, s.floors + 1):
        for c in range(1, s.comps_per_floor):
            L.append(f"&VENT TYPE = 'WALL' ID = 'd{f}_{c}' COMP_IDS = '{comp_id(f,c)}' '{comp_id(f,c+1)}' "
                     f"BOTTOM = 0 HEIGHT = {door_h:.3f} WIDTH = 0.9 FACE = 'RIGHT' OFFSET = {d/2:.3f} /")
    # vertical ceiling vents (UPPER comp first) stacking each column = stair/shaft
    shaft_area = max(0.5, comp_area * 0.02)
    for f in range(1, s.floors):
        for c in range(1, s.comps_per_floor + 1):
            L.append(f"&VENT TYPE = 'CEILING' ID = 'v{f}_{c}' COMP_IDS = '{comp_id(f+1,c)}' '{comp_id(f,c)}' "
                     f"AREA = {shaft_area:.3f} SHAPE = 'SQUARE' /")
    # exterior windows (front face of every compartment) sized by opening ratio
    win_area = max(0.5, comp_area * s.opening_ratio * 0.15)
    win_h = min(1.8, h * 0.6)
    win_w = max(0.5, min(win_area / win_h, w * 0.8))
    for f in range(1, s.floors + 1):
        for c in range(1, s.comps_per_floor + 1):
            L.append(f"&VENT TYPE = 'WALL' ID = 'w{f}_{c}' COMP_IDS = '{comp_id(f,c)}' 'OUTSIDE' "
                     f"BOTTOM = 0 HEIGHT = {win_h:.3f} WIDTH = {win_w:.3f} FACE = 'FRONT' OFFSET = 0.5 /")
    # fire
    fa = max(0.2, min(s.hrr_peak_kw / 1000.0, comp_area * 0.2))
    L.append(f"&FIRE ID = 'Fire' COMP_ID = '{comp_id(s.fire_floor,s.fire_comp)}' FIRE_ID = 'F1' "
             f"LOCATION = {w/2:.3f}, {d/2:.3f} /")
    L.append("&CHEM ID = 'F1' CARBON = 1 HYDROGEN = 4 OXYGEN = 0 NITROGEN = 0 CHLORINE = 0 "
             "HEAT_OF_COMBUSTION = 50000 RADIATIVE_FRACTION = 0.35 /")
    L.append("&TABL ID = 'F1' LABELS = 'TIME','HRR','HEIGHT','AREA','CO_YIELD','SOOT_YIELD','HCN_YIELD','HCL_YIELD','TRACE_YIELD' /")
    L.append("&TABL ID = 'F1' DATA = 0,0,0,0,0,0,0,0,0 /")
    L.append(f"&TABL ID = 'F1' DATA = {s.rise_time_s:.1f}, {s.hrr_peak_kw:.1f}, 0, {fa:.3f}, 0, {s.soot_yield:.4f}, 0, 0, 0 /")
    L.append(f"&TABL ID = 'F1' DATA = {s.rise_time_s + s.burn_plateau_s:.1f}, {s.hrr_peak_kw:.1f}, 0, {fa:.3f}, 0, {s.soot_yield:.4f}, 0, 0, 0 /")
    L.append(f"&TABL ID = 'F1' DATA = {s.rise_time_s + s.burn_plateau_s + s.decay_time_s:.1f}, 0, 0, 0, 0, 0, 0, 0, 0 /")
    L.append("&TAIL /")
    return "\n".join(L) + "\n"


def win_path(p: Path) -> str:
    """Convert a /mnt/c/... path to a Windows C:\\... path for cmd.exe."""
    sp = str(p.resolve())
    if sp.startswith("/mnt/") and len(sp) > 6:
        drive = sp[5].upper()
        return drive + ":" + sp[6:].replace("/", "\\")
    return sp


def _run_one_deck(args):
    """Run CFAST on a single deck via its own cmd.exe (with exit) + timeout."""
    deck_dir, name, timeout_each = args
    win_dir = win_path(deck_dir)
    sid = name[:-3]
    bat = deck_dir / f"_run_{sid}.bat"
    bat.write_text(f'@echo off\r\ncd /d {win_dir}\r\n"{CFAST_EXE_WIN}" "{name}"\r\nexit\r\n')
    try:
        subprocess.run(["cmd.exe", "/c", win_path(bat)], timeout=timeout_each,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try:
            bat.unlink()
        except OSError:
            pass
    return sid


def run_cfast_pool(deck_dir: Path, deck_names: list[str], workers: int = 6,
                   timeout_each: int = 180):
    """Run CFAST on all decks with a bounded pool of concurrent cmd.exe procs."""
    from concurrent.futures import ThreadPoolExecutor
    tasks = [(deck_dir, n, timeout_each) for n in deck_names]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(_run_one_deck, tasks):
            pass


def parse_compartments(csv_path: Path):
    """Return {comp_name: {'ult':[...], 'llt':[...]}}, times[]."""
    rows = list(csv.reader(csv_path.open()))
    codes, names = rows[0], rows[2]
    data = rows[4:]
    times = [float(r[0]) for r in data]
    out = {}
    for i, code in enumerate(codes):
        if code.startswith("ULT_") or code.startswith("LLT_"):
            nm = names[i]
            out.setdefault(nm, {})
            key = "ult" if code.startswith("ULT_") else "llt"
            out[nm][key] = [float(r[i]) for r in data]
    return out, times


def main():
    ap = argparse.ArgumentParser(description="Generate REAL CFAST building fire training data")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20260610)
    ap.add_argument("--run", action="store_true", help="also run CFAST on the decks")
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--collapse", action="store_true", help="bias scenarios toward collapse")
    ap.add_argument("--start-id", type=int, default=1, help="scenario id offset (e.g. 1001 to append)")
    args = ap.parse_args()

    decks_dir = args.out_dir / "cfast_decks"
    ts_dir = args.out_dir / "compartment_timeseries"
    decks_dir.mkdir(parents=True, exist_ok=True)
    ts_dir.mkdir(parents=True, exist_ok=True)

    scenarios = make_scenarios(args.count, args.seed, collapse=args.collapse, start_id=args.start_id)
    (args.out_dir / "scenarios.json").write_text(json.dumps([asdict(s) for s in scenarios], indent=2))
    for s in scenarios:
        (decks_dir / f"{s.scenario_id}.in").write_text(render_building_deck(s))
    print(f"wrote {len(scenarios)} CFAST decks -> {decks_dir}")

    if not args.run:
        print("(--run not set; decks only)")
        return

    names = [f"{s.scenario_id}.in" for s in scenarios]
    done = 0
    for i in range(0, len(names), args.batch_size):
        chunk = names[i:i + args.batch_size]
        run_cfast_pool(decks_dir, chunk, workers=args.workers)
        for nm in chunk:
            sid = nm[:-3]
            comp_csv = decks_dir / f"{sid}_compartments.csv"
            if not comp_csv.exists():
                print(f"  [MISS] {sid}: no CFAST output")
                continue
            try:
                comps, times = parse_compartments(comp_csv)
            except Exception as exc:
                print(f"  [PARSE-FAIL] {sid}: {exc}")
                continue
            json.dump({"scenario_id": sid, "times_s": times, "compartments": comps},
                      (ts_dir / f"{sid}.json").open("w"))
            done += 1
        print(f"  ran+parsed {min(i+args.batch_size, len(names))}/{len(names)}  (ok={done})", flush=True)
    print(f"DONE: {done}/{len(scenarios)} CFAST runs parsed -> {ts_dir}")


if __name__ == "__main__":
    main()
