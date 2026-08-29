"""High-fidelity FDS (CFD) fire subset — validates the CFAST bulk fire GT.

Generates an FDS deck for a multi-compartment floor (compartments in a row,
separated by walls with doorways, exterior window vents, a burner in the fire
compartment, and a TEMPERATURE device in each compartment), runs the real FDS
engine (via fds_local.bat), and parses per-compartment gas temperature.

FDS is CFD and heavy, so this is a small high-fidelity SUBSET used to validate /
calibrate the fast CFAST bulk dataset, not the primary 1000+ training set.

  python real_fire_fds.py --out-dir datasets/real_fire_fds --count 4 --run
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

FDS_LOCAL_BAT = r"C:\Program Files\firemodels\FDS6\bin\fds_local.bat"


@dataclass
class FDSScenario:
    scenario_id: str
    n_comp: int          # compartments in a row (one floor, hi-fi)
    comp_size_m: float   # square compartment side
    height_m: float
    hrr_kw: float
    rise_s: float
    plateau_s: float
    decay_s: float
    fire_comp: int
    cell_m: float
    t_end_s: float


def make_scenarios(count: int, seed: int):
    random.seed(seed)
    out = []
    for i in range(1, count + 1):
        n = random.choice([2, 3, 4])
        size = random.uniform(3.5, 5.0)
        out.append(FDSScenario(
            scenario_id=f"fds_{i:03d}", n_comp=n, comp_size_m=size,
            height_m=random.uniform(2.8, 3.5),
            hrr_kw=random.uniform(1500.0, 4000.0),
            rise_s=90.0, plateau_s=random.uniform(200.0, 400.0), decay_s=200.0,
            fire_comp=random.randint(1, n), cell_m=0.25,
            t_end_s=random.choice([300.0, 420.0]),
        ))
    return out


def render_fds_deck(s: FDSScenario) -> str:
    Lx = s.n_comp * s.comp_size_m
    Ly = s.comp_size_m
    Lz = s.height_m
    nx = int(round(Lx / s.cell_m)); ny = int(round(Ly / s.cell_m)); nz = int(round(Lz / s.cell_m))
    burner_side = max(0.5, min(math.sqrt(s.hrr_kw / 1000.0), s.comp_size_m * 0.5))
    hrrpua = s.hrr_kw / (burner_side ** 2)
    fx0 = (s.fire_comp - 1) * s.comp_size_m + (s.comp_size_m - burner_side) / 2
    L = []
    L.append(f"&HEAD CHID='{s.scenario_id}', TITLE='FDS hi-fi multi-compartment floor' /")
    L.append(f"&MESH IJK={nx},{ny},{nz}, XB=0.0,{Lx:.2f},0.0,{Ly:.2f},0.0,{Lz:.2f} /")
    L.append(f"&TIME T_END={s.t_end_s:.0f} /")
    L.append("&MISC TMPA=20. /")
    L.append("&REAC FUEL='PROPANE', SOOT_YIELD=0.02 /")
    L.append("&MATL ID='CONCRETE', CONDUCTIVITY=1.6, SPECIFIC_HEAT=0.88, DENSITY=2300., EMISSIVITY=0.9 /")
    L.append("&SURF ID='WALL', MATL_ID='CONCRETE', THICKNESS=0.15, COLOR='GRAY' /")
    # HRR ramp (rise -> plateau -> decay) via RAMP_Q
    L.append(f"&SURF ID='BURNER', HRRPUA={hrrpua:.1f}, RAMP_Q='fireramp', COLOR='RED' /")
    t1, t2, t3 = s.rise_s, s.rise_s + s.plateau_s, s.rise_s + s.plateau_s + s.decay_s
    L.append("&RAMP ID='fireramp', T=0.0, F=0.0 /")
    L.append(f"&RAMP ID='fireramp', T={t1:.0f}, F=1.0 /")
    L.append(f"&RAMP ID='fireramp', T={t2:.0f}, F=1.0 /")
    L.append(f"&RAMP ID='fireramp', T={t3:.0f}, F=0.0 /")
    # internal walls between compartments, each with a doorway HOLE
    for c in range(1, s.n_comp):
        xw = c * s.comp_size_m
        L.append(f"&OBST XB={xw-0.1:.2f},{xw+0.1:.2f},0.0,{Ly:.2f},0.0,{Lz:.2f}, SURF_ID='WALL' /")
        L.append(f"&HOLE XB={xw-0.15:.2f},{xw+0.15:.2f},{Ly/2-0.45:.2f},{Ly/2+0.45:.2f},0.0,2.0 /")
    # burner obstruction in the fire compartment
    L.append(f"&OBST XB={fx0:.2f},{fx0+burner_side:.2f},{Ly/2-burner_side/2:.2f},{Ly/2+burner_side/2:.2f},0.0,0.2, SURF_IDS='BURNER','INERT','INERT' /")
    # exterior window vents (front face, one opening per compartment)
    for c in range(1, s.n_comp + 1):
        cx = (c - 1) * s.comp_size_m + s.comp_size_m / 2
        L.append(f"&VENT XB={cx-0.6:.2f},{cx+0.6:.2f},0.0,0.0,0.0,1.6, SURF_ID='OPEN' /")
    # per compartment: (a) point temperature in upper region, (b) two-zone
    # UPPER-LAYER average temperature over a vertical line (== CFAST ULT, fair)
    for c in range(1, s.n_comp + 1):
        cx = (c - 1) * s.comp_size_m + s.comp_size_m / 2
        L.append(f"&DEVC ID='T_{c}', QUANTITY='TEMPERATURE', XYZ={cx:.2f},{Ly/2:.2f},{Lz*0.8:.2f} /")
        L.append(f"&DEVC ID='Tu_{c}', QUANTITY='UPPER TEMPERATURE', "
                 f"XB={cx:.2f},{cx:.2f},{Ly/2:.2f},{Ly/2:.2f},0.0,{Lz:.2f} /")
    L.append("&TAIL /")
    return "\n".join(L) + "\n"


def win_path(p: Path) -> str:
    sp = str(p.resolve())
    if sp.startswith("/mnt/") and len(sp) > 6:
        return sp[5].upper() + ":" + sp[6:].replace("/", "\\")
    return sp


def run_fds(deck_dir: Path, casename: str, timeout_s: int = 3600):
    win_dir = win_path(deck_dir)
    bat = deck_dir / f"_run_{casename}.bat"
    bat.write_text(f'@echo off\r\ncd /d {win_dir}\r\n'
                   f'call "{FDS_LOCAL_BAT}" -p 1 -o 4 {casename}.fds\r\nexit\r\n')
    try:
        subprocess.run(["cmd.exe", "/c", win_path(bat)], timeout=timeout_s,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try:
            bat.unlink()
        except OSError:
            pass


def parse_devc(csv_path: Path):
    rows = list(csv.reader(csv_path.open()))
    names = rows[1]                      # row0=units, row1=names (Time, T_1, ...)
    data = rows[2:]
    times = [float(r[0]) for r in data]
    out = {}
    for i, nm in enumerate(names):
        clean = nm.strip().strip('"')
        if clean.startswith("T_") or clean.startswith("Tu_"):
            out[clean] = [float(r[i]) for r in data]
    return out, times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    decks = args.out_dir / "fds_decks"; ts = args.out_dir / "devc_timeseries"
    decks.mkdir(parents=True, exist_ok=True); ts.mkdir(parents=True, exist_ok=True)

    scenarios = make_scenarios(args.count, args.seed)
    (args.out_dir / "scenarios.json").write_text(json.dumps([asdict(s) for s in scenarios], indent=2))
    for s in scenarios:
        (decks / f"{s.scenario_id}.fds").write_text(render_fds_deck(s))
    print(f"wrote {len(scenarios)} FDS decks -> {decks}")
    if not args.run:
        return
    done = 0
    for s in scenarios:
        run_fds(decks, s.scenario_id)
        dev = decks / f"{s.scenario_id}_devc.csv"
        if not dev.exists():
            print(f"  [MISS] {s.scenario_id}")
            continue
        temps, times = parse_devc(dev)
        json.dump({"scenario_id": s.scenario_id, "times_s": times, "devc": temps},
                  (ts / f"{s.scenario_id}.json").open("w"))
        done += 1
        peaks = {k: round(max(v), 1) for k, v in temps.items()}
        print(f"  {s.scenario_id}: peaks {peaks}", flush=True)
    print(f"DONE: {done}/{len(scenarios)} FDS runs -> {ts}")


if __name__ == "__main__":
    main()
