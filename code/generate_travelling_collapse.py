"""Stage 2 of the fire-collapse realism fix: generate a TRAVELLING-fire collapse
dataset.  Single-compartment fires (the old collapse_fire) physically cannot
cause global collapse except via post-flashover column crush; genuine
fire-induced progressive collapse needs MULTIPLE storeys heated at once.

This builds varied buildings, ignites a travelling fire that spreads floor-by-
floor upward (multiple time-delayed &FIRE objects per real CFAST), runs CFAST,
then OpenSees-thermal + the extent-aware damage_state.  Because many storeys go
past _T_SEVERE together, these are PHYSICALLY genuine collapse labels.

  python code/generate_travelling_collapse.py --count 80
"""

from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_fire_cfast as rfc
import fire_structural_opensees as fs

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "datasets" / "collapse_fire_travelling"
CAL = 2.23


def render_travelling_deck(floors, area, floor_h, origin, hrr, rise, plateau, decay, spread_delay, comp=1):
    """Parameterised travelling-fire CFAST deck (generalises myhome_fire_spread)."""
    comp_area = area / 2; w = math.sqrt(comp_area); dd = comp_area / w; h = floor_h
    fires = list(range(origin, floors + 1))
    ig_max = (fires[-1] - origin) * spread_delay
    sim_time = ig_max + rise + plateau + decay + 600
    L = ["&HEAD VERSION = 7600, TITLE = 'travelling fire' /",
         f"&TIME SIMULATION = {sim_time:.0f} PRINT = 120 SPREADSHEET = 30 /",
         "&INIT PRESSURE = 101325 RELATIVE_HUMIDITY = 50 INTERIOR_TEMPERATURE = 20 EXTERIOR_TEMPERATURE = 20 /",
         "&MATL ID = 'CONC' MATERIAL = 'Concrete' CONDUCTIVITY = 1.75 DENSITY = 2200 "
         "SPECIFIC_HEAT = 1.0 THICKNESS = 0.15 EMISSIVITY = 0.94 /"]
    for f in range(1, floors + 1):
        for c in (1, 2):
            L.append(f"&COMP ID = 'R{f}_{c}' DEPTH = {dd:.3f} HEIGHT = {h:.3f} WIDTH = {w:.3f} "
                     f"CEILING_MATL_ID = 'CONC' WALL_MATL_ID = 'CONC' FLOOR_MATL_ID = 'CONC' "
                     f"ORIGIN = {(c-1)*w:.3f},0,{(f-1)*h:.3f} /")
    door_h = min(2.1, h * 0.7)
    for f in range(1, floors + 1):
        L.append(f"&VENT TYPE = 'WALL' ID = 'd{f}' COMP_IDS = 'R{f}_1' 'R{f}_2' "
                 f"BOTTOM = 0 HEIGHT = {door_h:.3f} WIDTH = 0.9 FACE = 'RIGHT' OFFSET = {dd/2:.3f} /")
    shaft = max(0.5, comp_area * 0.02)
    for f in range(1, floors):
        for c in (1, 2):
            L.append(f"&VENT TYPE = 'CEILING' ID = 'v{f}_{c}' COMP_IDS = 'R{f+1}_{c}' 'R{f}_{c}' "
                     f"AREA = {shaft:.3f} SHAPE = 'SQUARE' /")
    win_w = max(0.5, min(comp_area * 0.10 * 0.15 / min(1.8, h*0.6), w * 0.8)); win_h = min(1.8, h*0.6)
    for f in range(1, floors + 1):
        for c in (1, 2):
            L.append(f"&VENT TYPE = 'WALL' ID = 'w{f}_{c}' COMP_IDS = 'R{f}_{c}' 'OUTSIDE' "
                     f"BOTTOM = 0 HEIGHT = {win_h:.3f} WIDTH = {win_w:.3f} FACE = 'FRONT' OFFSET = 0.5 /")
    fa = max(0.2, min(hrr / 1000.0, comp_area * 0.2))
    for f in fires:
        ig = (f - origin) * spread_delay; fid = f"F{f}"
        L.append(f"&FIRE ID = 'Fire{f}' COMP_ID = 'R{f}_{comp}' FIRE_ID = '{fid}' LOCATION = {w/2:.3f}, {dd/2:.3f} /")
        L.append(f"&CHEM ID = '{fid}' CARBON = 1 HYDROGEN = 4 OXYGEN = 0 NITROGEN = 0 CHLORINE = 0 "
                 "HEAT_OF_COMBUSTION = 50000 RADIATIVE_FRACTION = 0.35 /")
        L.append(f"&TABL ID = '{fid}' LABELS = 'TIME','HRR','HEIGHT','AREA','CO_YIELD','SOOT_YIELD','HCN_YIELD','HCL_YIELD','TRACE_YIELD' /")
        L.append(f"&TABL ID = '{fid}' DATA = {ig:.1f},0,0,0,0,0,0,0,0 /")
        L.append(f"&TABL ID = '{fid}' DATA = {ig+rise:.1f},{hrr:.1f},0,{fa:.3f},0,0.03,0,0,0 /")
        L.append(f"&TABL ID = '{fid}' DATA = {ig+rise+plateau:.1f},{hrr:.1f},0,{fa:.3f},0,0.03,0,0,0 /")
        L.append(f"&TABL ID = '{fid}' DATA = {ig+rise+plateau+decay:.1f},0,0,0,0,0,0,0,0 /")
    L.append("&TAIL /")
    return "\n".join(L) + "\n", sim_time


def make_scenarios(count, seed=7):
    """Varied travelling-fire collapse scenarios (LCG RNG; Math.random unavailable)."""
    floors_opts = [8, 10, 12, 14, 16, 18, 20, 22, 27]
    rng = seed
    def nxt(n):
        nonlocal rng
        rng = (1103515245 * rng + 12345) & 0x7fffffff
        return rng % n
    scen = []
    for i in range(1, count + 1):
        fl = floors_opts[nxt(len(floors_opts))]
        area = 120 + nxt(7) * 20          # 120..240 (smaller -> hotter, ventilation-limited)
        origin = 1 + nxt(min(3, fl - 2))  # low origin
        hrr = 8000 + nxt(9) * 1000        # 8000..16000 kW (post-flashover intensity)
        delay = 45 + nxt(5) * 15          # 45..105 s (smaller = more simultaneous heating)
        plateau = 500 + nxt(5) * 100      # 500..900 s
        scen.append({"scenario_id": f"tfire_{i:04d}", "floors": fl, "floor_area_m2": float(area),
                     "floor_height_m": 2.9, "origin_floor": origin, "hrr_peak_kw": hrr,
                     "rise_time_s": 100, "burn_plateau_s": plateau, "decay_time_s": 250,
                     "spread_delay_s": delay})
    return scen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=80)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    decks = OUT / "cfast_decks"; decks.mkdir(parents=True, exist_ok=True)
    ts_dir = OUT / "compartment_timeseries"; ts_dir.mkdir(parents=True, exist_ok=True)
    struct = OUT / "structural"; struct.mkdir(parents=True, exist_ok=True)

    scen = make_scenarios(a.count)
    (OUT / "scenarios.json").write_text(json.dumps(scen, indent=1))
    names = []
    for s in scen:
        deck, st = render_travelling_deck(s["floors"], s["floor_area_m2"], s["floor_height_m"],
            s["origin_floor"], s["hrr_peak_kw"], s["rise_time_s"], s["burn_plateau_s"],
            s["decay_time_s"], s["spread_delay_s"])
        (decks / f"{s['scenario_id']}.in").write_text(deck)
        names.append(f"{s['scenario_id']}.in")
    print(f"running {len(names)} travelling-fire CFAST decks (workers={a.workers})...", flush=True)
    rfc.run_cfast_pool(decks, names, workers=a.workers, timeout_each=600)

    # parse + structural label
    from collections import Counter
    records = []
    for s in scen:
        sid = s["scenario_id"]; fl = s["floors"]; origin = s["origin_floor"]
        cp = decks / f"{sid}_compartments.csv"
        if not cp.exists():
            records.append({"scenario_id": sid, "error": "no CFAST output"}); continue
        comps, times = rfc.parse_compartments(cp)
        per_comp = {}; per_floor = {}
        for k, v in comps.items():
            f, c = k[1:].split("_"); f = int(f); c = int(c)
            per_comp.setdefault(f, {})[c] = v["ult"]
            per_floor[f] = max(per_floor.get(f, 0.0), max(v["ult"]))
        json.dump({"scenario_id": sid, "times_s": times,
                   "compartments": {k: {"ult": v["ult"], "llt": v["llt"]} for k, v in comps.items()}},
                  (ts_dir / f"{sid}.json").open("w"))
        # travelling fire: every floor from origin up is a burning (fire) floor -> ×CAL
        fire_floors = set(range(origin, fl + 1))
        peakT = {f: min(1200.0, 20 + (T - 20) * (CAL if f in fire_floors else 1.0))
                 for f, T in per_floor.items()}
        geom = {"floors": fl, "floor_area_m2": s["floor_area_m2"],
                "floor_height_m": s["floor_height_m"], "fire_floor": origin}
        try:
            fe = fs.analyze_fire_frame(peakT, geom)
            level, label = fs.damage_state(fe)
            rec = {"scenario_id": sid, "fire_floor": origin, "floors": fl,
                   "engine": "CFAST", "label_source": "travelling_cfast_to_opensees_thermal_extent_gated",
                   "max_hot_floor_temp_c": round(fe["max_hot_T"], 2),
                   "hot_floors": fe["hot_floors"], "severe_hot_floors": fe.get("severe_hot_floors", 0),
                   "max_interstory_drift_ratio": round(fe["max_idr"], 6),
                   "max_col_axial_dcr": round(fe.get("max_col_axial_dcr", 0.0), 4),
                   "thermal_converged": fe["thermal_converged"],
                   "gt_risk_level": level, "gt_risk_label": label, "hazard": "fire"}
        except Exception as exc:
            rec = {"scenario_id": sid, "error": str(exc)[:160]}
        records.append(rec)
        if "error" not in rec:
            print(f"  {sid}: floors {fl}, severe={rec['severe_hot_floors']}, "
                  f"peak {rec['max_hot_floor_temp_c']:.0f}C -> {rec['gt_risk_level']}", flush=True)

    ok = [r for r in records if "error" not in r]
    dist = Counter(r["gt_risk_level"] for r in ok)
    report = {"summary": {"n_scenarios": len(ok), "errors": len(records) - len(ok),
                          "label_distribution": dict(dist),
                          "damage_state": "extent-aware (v2): travelling fire, genuine collapse"},
              "scenarios": records}
    (struct / "fire_gt_labels.json").write_text(json.dumps(report, indent=2))
    print(f"=== travelling-fire collapse dataset: {dict(dist)} (errors {len(records)-len(ok)}) ===")
    print(f"  -> {struct/'fire_gt_labels.json'}")


if __name__ == "__main__":
    main()
