"""Travelling-fire (spread) variant for the myhome building: the fire ignites
floor-by-floor UP the building (flame extension / shaft spread), so the whole
building progressively heats up. Implemented in real CFAST with multiple
time-delayed &FIRE objects.
"""

from __future__ import annotations
import json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_fire_cfast as rfc

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "datasets" / "myhome"
FLOORS = 27; AREA = 206.0548; FLOOR_H = 2.9


def render_spread_deck(origin_floor, hrr, rise, plateau, decay, spread_delay, comp=1):
    """CFAST deck where the fire ignites floor-by-floor upward from origin_floor."""
    comp_area = AREA / 2; w = math.sqrt(comp_area); dd = comp_area / w; h = FLOOR_H
    fires = list(range(origin_floor, FLOORS + 1))      # spread upward to the top
    ig_max = (fires[-1] - origin_floor) * spread_delay
    sim_time = ig_max + rise + plateau + decay + 600
    L = [f"&HEAD VERSION = 7600, TITLE = 'myhome travelling fire' /",
         f"&TIME SIMULATION = {sim_time:.0f} PRINT = 120 SPREADSHEET = 30 /",
         "&INIT PRESSURE = 101325 RELATIVE_HUMIDITY = 50 INTERIOR_TEMPERATURE = 20 EXTERIOR_TEMPERATURE = 20 /",
         "&MATL ID = 'CONC' MATERIAL = 'Concrete' CONDUCTIVITY = 1.75 DENSITY = 2200 "
         "SPECIFIC_HEAT = 1.0 THICKNESS = 0.15 EMISSIVITY = 0.94 /"]
    for f in range(1, FLOORS + 1):
        for c in (1, 2):
            L.append(f"&COMP ID = 'R{f}_{c}' DEPTH = {dd:.3f} HEIGHT = {h:.3f} WIDTH = {w:.3f} "
                     f"CEILING_MATL_ID = 'CONC' WALL_MATL_ID = 'CONC' FLOOR_MATL_ID = 'CONC' "
                     f"ORIGIN = {(c-1)*w:.3f},0,{(f-1)*h:.3f} /")
    door_h = min(2.1, h * 0.7)
    for f in range(1, FLOORS + 1):
        L.append(f"&VENT TYPE = 'WALL' ID = 'd{f}' COMP_IDS = 'R{f}_1' 'R{f}_2' "
                 f"BOTTOM = 0 HEIGHT = {door_h:.3f} WIDTH = 0.9 FACE = 'RIGHT' OFFSET = {dd/2:.3f} /")
    shaft = max(0.5, comp_area * 0.02)
    for f in range(1, FLOORS):
        for c in (1, 2):
            L.append(f"&VENT TYPE = 'CEILING' ID = 'v{f}_{c}' COMP_IDS = 'R{f+1}_{c}' 'R{f}_{c}' "
                     f"AREA = {shaft:.3f} SHAPE = 'SQUARE' /")
    win_w = max(0.5, min(comp_area * 0.10 * 0.15 / min(1.8, h*0.6), w * 0.8)); win_h = min(1.8, h*0.6)
    for f in range(1, FLOORS + 1):
        for c in (1, 2):
            L.append(f"&VENT TYPE = 'WALL' ID = 'w{f}_{c}' COMP_IDS = 'R{f}_{c}' 'OUTSIDE' "
                     f"BOTTOM = 0 HEIGHT = {win_h:.3f} WIDTH = {win_w:.3f} FACE = 'FRONT' OFFSET = 0.5 /")
    fa = max(0.2, min(hrr / 1000.0, comp_area * 0.2))
    for f in fires:
        ig = (f - origin_floor) * spread_delay
        fid = f"F{f}"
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


def main():
    # 2 travelling-fire scenarios from low floors
    cfg = [(2, 4000, 100, 400, 250, 90, "travelling fire (floor 2 -> up)"),
           (5, 5000, 100, 500, 250, 75, "fast travelling fire (floor 5 -> up)")]
    decks = OUT / "fire_spread" / "cfast_decks"; decks.mkdir(parents=True, exist_ok=True)
    names = []
    meta = {}
    for i, (of, hrr, rise, plat, dec, dly, lab) in enumerate(cfg, 1):
        sid = f"myhome_spread_{i}"
        deck, st = render_spread_deck(of, hrr, rise, plat, dec, dly)
        (decks / f"{sid}.in").write_text(deck)
        names.append(f"{sid}.in"); meta[sid] = (of, lab)
        print(f"{sid}: origin floor {of}, spreads up to 27, sim {st:.0f}s")
    print("running CFAST (travelling fire, large decks)...", flush=True)
    rfc.run_cfast_pool(decks, names, workers=2, timeout_each=600)
    for sid, (of, lab) in meta.items():
        cp = decks / f"{sid}_compartments.csv"
        if not cp.exists():
            print(f"  [MISS] {sid}"); continue
        comps, times = rfc.parse_compartments(cp)
        per_comp = {}; per_floor = {}
        for k, v in comps.items():
            fl, c = k[1:].split("_"); fl = int(fl); c = int(c)
            per_comp.setdefault(fl, {})[c] = v["ult"]
            per_floor[fl] = [max(per_floor.get(fl, [0]*len(v["ult"]))[j], v["ult"][j]) for j in range(len(v["ult"]))]
        json.dump({"hazard": "fire", "scenario_id": sid, "label": lab, "fire_floor": of,
                   "times_s": times, "per_floor": per_floor, "per_comp_temp": per_comp},
                  (OUT / f"{sid}.json").open("w"))
        nhot = sum(1 for v in per_floor.values() if max(v) > 100)
        peak = max(max(v) for v in per_floor.values())
        print(f"  {sid}: peak {peak:.0f}C, floors >100C = {nhot}/27", flush=True)


if __name__ == "__main__":
    main()
