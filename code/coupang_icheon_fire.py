# -*- coding: utf-8 -*-
"""Icheon Coupang (Deokpyeong) logistics-center fire (2021-06-17) — FDS reconstruction.

Representative multi-level warehouse cross-section reflecting the documented building:
basement level 2 (B2) up to 4F (six stacked tall storeys), a vertical shaft connecting
the floors, and a combustible insulation (urethane sandwich-panel) facade. Reproduces:
  - B2 electrical ignition at a storage rack (spark from an outlet on a shelf, 05:36),
  - two spread mechanisms:
      (a) rack-to-rack / floor-to-floor via the BLUE storage racks (primary fuel),
      (b) fire climbing the combustible INSULATION facade between floors (GOLD),
        which leads the rack involvement on each storey,
  - buoyant smoke rising through the shaft and filling every level B2 -> 4F,
  - NO sprinklers (delayed then deactivated in the incident).

The ignition SEQUENCE is time-compressed and deliberately slow; the smoke and thermal
fields at each instant are full FDS CFD. Not the full 127,000 m^2 footprint.

  python code/coupang_icheon_fire.py --build [--run]
"""
from __future__ import annotations
import argparse, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "datasets" / "coupang_icheon_fds"
DECKS = D / "fds_decks"
FDS_LOCAL_BAT = r"C:\Program Files\firemodels\FDS6\bin\fds_local.bat"
CHID = "coupang_icheon"

# ---- geometry (m): tall warehouse storeys, 6 levels B2..4F ----
LX, LY = 24.0, 6.0
DX = 0.40
CLEAR = 5.0
SLAB = 0.5
LEVELS = [("B2", 0.0), ("B1", 5.5), ("1F", 11.0), ("2F", 16.5), ("3F", 22.0), ("4F", 27.5)]
LZ = LEVELS[-1][1] + CLEAR + SLAB          # 33.0
YC = LY / 2.0
SHAFT_X0, SHAFT_X1 = 18.0, 22.0
T_END = 540.0                               # slower spread -> longer run

RACK_X = [5.0, 12.0]
RACK_W = 2.4; RACK_Y0, RACK_Y1 = 1.0, 5.0; RACK_H = 4.2
HRRPUA_RACK = 230.0
HRRPUA_INSUL = 150.0
GROW = 30.0

# floor "arrival" ignition (s) — slow, time-compressed upward spread
ARRIVE = {"B2": 0.0, "B1": 110.0, "1F": 200.0, "2F": 290.0, "3F": 380.0, "4F": 470.0}
VENT_MODE = "fail"       # 'fail' = passive vents only (as in the incident); 'work' = mechanical exhaust
SUPP = 1.0               # suppression factor on fire HRR: 1.0 = sprinkler failed; <1 = sprinkler controlling
INSUL_ON = True          # combustible insulation facade on/off
LOAD = 1.0               # fire-load (rack HRRPUA) scale: high=1.0, low<1


def ramp(rid, t_ign):
    if t_ign >= T_END:   # never ignites within the simulated window (e.g., shortened T_END)
        return [f"&RAMP ID='{rid}', T=0.0, F=0.0 /", f"&RAMP ID='{rid}', T={T_END:.0f}, F=0.0 /"]
    pts = [(0.0, 0.0)]
    if t_ign > 0.0:
        pts.append((t_ign, 0.0))
    t_full = min(t_ign + GROW, T_END)
    pts.append((t_full, 1.0))
    if T_END > t_full + 0.5:
        pts.append((T_END, 1.0))
    return [f"&RAMP ID='{rid}', T={t:.0f}, F={f:.1f} /" for t, f in pts]


def rack_ign(level, i):
    if level == "B2":
        return 0.0 if i == 0 else 40.0
    return ARRIVE[level] + (0.0 if i == 0 else 30.0)


def insul_ign(level):
    # insulation leads the racks on each storey (fast facade spread)
    return 20.0 if level == "B2" else max(0.0, ARRIVE[level] - 35.0)


def build_deck():
    nx, ny, nz = round(LX/DX), round(LY/DX), round(LZ/DX)
    L = [f"&HEAD CHID='{CHID}', TITLE='Icheon Coupang logistics-center fire (2021) - B2..4F representative reconstruction' /",
         f"&MESH IJK={nx},{ny},{nz}, XB=0.0,{LX:.1f},0.0,{LY:.1f},0.0,{LZ:.1f} /",
         f"&TIME T_END={T_END:.0f} /",
         "&MISC TMPA=20. /",
         "&DUMP DT_SLCF=3.0, DT_DEVC=3.0, SMOKE3D=.TRUE. /",
         "&REAC FUEL='PROPANE', SOOT_YIELD=0.13, CO_YIELD=0.02 /",
         "&MATL ID='CONCRETE', CONDUCTIVITY=1.6, SPECIFIC_HEAT=0.88, DENSITY=2300., EMISSIVITY=0.9 /",
         "&MATL ID='PINE', CONDUCTIVITY=0.15, SPECIFIC_HEAT=1.4, DENSITY=520., EMISSIVITY=0.9 /",
         "&MATL ID='URETHANE', CONDUCTIVITY=0.05, SPECIFIC_HEAT=1.5, DENSITY=40., EMISSIVITY=0.9 /",
         "&SURF ID='LINING', MATL_ID='CONCRETE', THICKNESS=0.30, COLOR='GRAY 60' /",
         "&SURF ID='RACKBODY', MATL_ID='PINE', THICKNESS=0.05, COLOR='BLUE' /"]

    # rack burners (BLUE storage) + insulation-panel burners (GOLD facade)
    for name, zf in LEVELS:
        for i, cx in enumerate(RACK_X):
            rid = f"{name}R{i+1}"
            L.append(f"&SURF ID='{rid}', HRRPUA={HRRPUA_RACK*SUPP*LOAD:.0f}, RAMP_Q='q{rid}', COLOR='RED' /")
            L += ramp(f"q{rid}", rack_ign(name, i))
        if INSUL_ON:
            iid = f"{name}INS"
            L.append(f"&SURF ID='{iid}', HRRPUA={HRRPUA_INSUL*SUPP:.0f}, RAMP_Q='q{iid}', "
                     f"MATL_ID='URETHANE', THICKNESS=0.08, COLOR='GOLD' /")
            L += ramp(f"q{iid}", insul_ign(name))

    # enclosure closed by default
    L += ["&VENT MB='ZMIN', SURF_ID='LINING' /", "&VENT MB='ZMAX', SURF_ID='LINING' /",
          "&VENT MB='XMIN', SURF_ID='LINING' /", "&VENT MB='XMAX', SURF_ID='LINING' /",
          "&VENT MB='YMIN', SURF_ID='LINING' /", "&VENT MB='YMAX', SURF_ID='LINING' /"]
    # B2 loading-dock door (air inlet) — both cases
    L.append("&VENT XB=0.0,0.0,1.5,4.5,0.6,3.6, SURF_ID='OPEN' /")
    if VENT_MODE == "work":
        # EFFECTIVE smoke venting: large passive roof openings + large per-floor wall openings
        L.append(f"&VENT XB=2.0,10.0,1.0,5.0,{LZ:.1f},{LZ:.1f}, SURF_ID='OPEN' /")
        L.append(f"&VENT XB=12.0,20.0,1.0,5.0,{LZ:.1f},{LZ:.1f}, SURF_ID='OPEN' /")
        for name, zf in LEVELS:   # big smoke-release opening per storey (shaft side wall)
            L.append(f"&VENT XB=13.0,22.0,{LY:.1f},{LY:.1f},{zf+2.3:.2f},{zf+4.8:.2f}, SURF_ID='OPEN' /")
    else:
        # 'fail' (as in the incident): nearly sealed — only two small passive roof vents
        L.append(f"&VENT XB=5.0,7.0,2.5,3.5,{LZ:.1f},{LZ:.1f}, SURF_ID='OPEN' /")
        L.append(f"&VENT XB=14.0,16.0,2.5,3.5,{LZ:.1f},{LZ:.1f}, SURF_ID='OPEN' /")

    # floor slabs between levels, each with the shaft opening
    for name, zf in LEVELS[1:]:
        z0 = zf - SLAB
        L.append(f"&OBST XB=0.0,{SHAFT_X0:.1f},0.0,{LY:.1f},{z0:.2f},{zf:.2f}, SURF_ID='LINING' /")
        L.append(f"&OBST XB={SHAFT_X1:.1f},{LX:.1f},0.0,{LY:.1f},{z0:.2f},{zf:.2f}, SURF_ID='LINING' /")

    # BLUE storage racks (combustible; red burner top, blue body)
    for name, zf in LEVELS:
        for i, cx in enumerate(RACK_X):
            rid = f"{name}R{i+1}"
            L.append(f"&OBST XB={cx-RACK_W/2:.2f},{cx+RACK_W/2:.2f},{RACK_Y0:.2f},{RACK_Y1:.2f},"
                     f"{zf+0.2:.2f},{zf+RACK_H:.2f}, SURF_IDS='{rid}','RACKBODY','RACKBODY' /")

    # GOLD insulation facade (urethane sandwich panel) on XMAX wall, one panel per storey.
    # Burning face is the interior (-x / xmin) side -> fire climbs the facade between floors.
    # SURF_ID6 order = (xmin, xmax, ymin, ymax, zmin, zmax)
    for name, zf in LEVELS:
        iid = f"{name}INS" if INSUL_ON else "LINING"
        L.append(f"&OBST XB={LX-0.4:.2f},{LX:.2f},0.5,{LY-0.5:.1f},{zf+0.2:.2f},{zf+CLEAR:.2f}, "
                 f"SURF_ID6='{iid}','LINING','LINING','LINING','LINING','{iid}' /")

    # slices
    z_B2 = 2.5; z_2F = LEVELS[3][1] + 2.5
    L += [f"&SLCF PBY={YC:.1f}, QUANTITY='TEMPERATURE' /",
          f"&SLCF PBY={YC:.1f}, QUANTITY='MASS FRACTION', SPEC_ID='SOOT' /",
          f"&SLCF PBZ={z_2F:.1f}, QUANTITY='MASS FRACTION', SPEC_ID='SOOT' /",
          f"&SLCF PBZ={z_B2:.1f}, QUANTITY='MASS FRACTION', SPEC_ID='SOOT' /",
          f"&SLCF PBY={YC:.1f}, QUANTITY='HRRPUV' /",
          f"&SLCF PBY={YC:.1f}, QUANTITY='VOLUME FRACTION', SPEC_ID='CARBON MONOXIDE' /"]
    L += ["&ISOF QUANTITY='TEMPERATURE', VALUE=200.,500. /"]
    for name, zf in LEVELS:
        L.append(f"&DEVC ID='T_{name}', QUANTITY='TEMPERATURE', XYZ={SHAFT_X0-1.0:.1f},{YC:.1f},{zf+2.5:.1f} /")
    L.append("&TAIL /")
    return "\n".join(L) + "\n", (nx, ny, nz)


def win_path(p: Path) -> str:
    s = str(p)
    if s.startswith("/mnt/"):
        s = s[5].upper() + ":" + s[6:].replace("/", "\\")
    return s


def run_fds(timeout_s=36000):
    bat = DECKS / f"_run_{CHID}.bat"
    bat.write_text(f'cd /d "{win_path(DECKS)}"\r\n'
                   f'call "{FDS_LOCAL_BAT}" -p 1 -o 4 {CHID}.fds\r\nexit\r\n')
    subprocess.run(["cmd.exe", "/c", win_path(bat)], timeout=timeout_s)


def main():
    global CHID, T_END, VENT_MODE, SUPP, INSUL_ON, LOAD
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--vent", choices=["fail", "work"], default="fail")
    ap.add_argument("--tend", type=float, default=None)
    ap.add_argument("--suffix", type=str, default="")
    ap.add_argument("--supp", type=float, default=1.0)
    ap.add_argument("--insul", choices=["on","off"], default="on")
    ap.add_argument("--load", type=float, default=1.0)
    args = ap.parse_args()
    VENT_MODE = args.vent
    SUPP = args.supp
    INSUL_ON = (args.insul=='on')
    LOAD = args.load
    if args.tend:
        T_END = args.tend
    if args.suffix:
        CHID = f"{CHID}_{args.suffix}"
    DECKS.mkdir(parents=True, exist_ok=True)
    deck, ijk = build_deck()
    (DECKS / f"{CHID}.fds").write_text(deck)
    print(f"deck: {DECKS/(CHID+'.fds')}")
    print(f"levels: {[n for n,_ in LEVELS]}  LZ={LZ:.1f}m  mesh IJK={ijk} = {ijk[0]*ijk[1]*ijk[2]:,} cells  T_END={T_END:.0f}s")
    if args.run:
        run_fds()


if __name__ == "__main__":
    main()
