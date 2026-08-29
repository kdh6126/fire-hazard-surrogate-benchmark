# -*- coding: utf-8 -*-
"""Bridge-collapse gas-main rupture — city-gas (methane) dispersion (FDS).

Scenario: an urban overpass collapses and severs a buried city-gas (methane) main.
Methane (lighter than air) jets from the rupture, rises buoyantly and disperses, while
partly accumulating under the collapsed deck (a confined flammable pocket). We track the
methane volume fraction and the FLAMMABLE envelope (LEL 5% -- UEL 15% for methane).
No ignition is modelled (dispersion only); the flammable region marks where an ignition
source would cause a flash fire / vapour-cloud explosion.

  python code/gasleak_bridge_fds.py --build [--run]
"""
from __future__ import annotations
import argparse, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "datasets" / "gasleak_bridge_fds"
DECKS = D / "fds_decks"
FDS_LOCAL_BAT = r"C:\Program Files\firemodels\FDS6\bin\fds_local.bat"
CHID = "gasleak_bridge"

LX, LY, LZ = 36.0, 18.0, 15.0
DX = 0.5
YC = LY / 2.0
T_END = 150.0

# rupture (gas main) location + strength
LEAK_X, LEAK_Y = 10.0, YC
LEAK_W = 0.8                 # square rupture side (m)
LEAK_MFLUX = 1.5             # methane mass flux (kg/m2/s) at the rupture
WIND = 0.0                   # longitudinal wind at XMIN (m/s); 0 = calm (open end)
PLANES = True                # emit z-plane stack (for 3D cloud reconstruction)

GAS_SPEC = "METHANE"         # 누출 가스 종류
GASPROP = {"METHANE": (0.05, 0.15, "메탄(도시가스, 경량)"),
           "PROPANE": (0.021, 0.095, "프로판(LPG, 중량)"),
           "HYDROGEN": (0.04, 0.75, "수소(초경량)")}
LEL, UEL = GASPROP[GAS_SPEC][0], GASPROP[GAS_SPEC][1]


def build_deck():
    nx, ny, nz = round(LX/DX), round(LY/DX), round(LZ/DX)
    L = [f"&HEAD CHID='{CHID}', TITLE='Bridge-collapse gas-main rupture - methane dispersion' /",
         f"&MESH IJK={nx},{ny},{nz}, XB=0.0,{LX:.1f},0.0,{LY:.1f},0.0,{LZ:.1f} /",
         f"&TIME T_END={T_END:.0f} /",
         "&MISC TMPA=15. /",                       # mild ambient
         "&DUMP DT_SLCF=2.5, DT_DEVC=2.5, DT_ISOF=2.5 /",
         f"&SPEC ID='{GAS_SPEC}' /",
         "&MATL ID='CONCRETE', CONDUCTIVITY=1.6, SPECIFIC_HEAT=0.88, DENSITY=2300., EMISSIVITY=0.9 /",
         "&SURF ID='GROUND', MATL_ID='CONCRETE', THICKNESS=0.3, COLOR='GRAY 40' /",
         "&SURF ID='STRUCT', MATL_ID='CONCRETE', THICKNESS=0.3, COLOR='GRAY 70' /",
         # methane rupture jet (pure methane, upward)
         f"&SURF ID='LEAK', MASS_FLUX(1)={LEAK_MFLUX:.2f}, SPEC_ID(1)='{GAS_SPEC}', TMP_FRONT=15., COLOR='CYAN' /"]

    # atmosphere: ground inert; sides + top open. XMIN = wind supply if WIND>0
    L.append("&VENT MB='ZMIN', SURF_ID='GROUND' /")
    if WIND > 0.0:
        L.append(f"&SURF ID='WIND', VEL={WIND:.2f}, TMP_FRONT=15. /")
        L.append("&VENT MB='XMIN', SURF_ID='WIND' /")
    else:
        L.append("&VENT MB='XMIN', SURF_ID='OPEN' /")
    L += ["&VENT MB='XMAX', SURF_ID='OPEN' /",
          "&VENT MB='YMIN', SURF_ID='OPEN' /", "&VENT MB='YMAX', SURF_ID='OPEN' /",
          "&VENT MB='ZMAX', SURF_ID='OPEN' /"]

    # broken pipe stub at the rupture — methane injected from its TOP face (SURF_IDS=top,sides,bottom)
    L.append(f"&OBST XB={LEAK_X-LEAK_W/2:.2f},{LEAK_X+LEAK_W/2:.2f},"
             f"{LEAK_Y-LEAK_W/2:.2f},{LEAK_Y+LEAK_W/2:.2f},0.0,0.5, SURF_IDS='LEAK','INERT','INERT' /")

    # ---- collapsed overpass ----
    # standing pier (column) at x~3
    L.append(f"&OBST XB=2.5,3.5,7.0,11.0,0.0,6.0, SURF_ID='STRUCT' /")
    # partially-collapsed deck slab: one end on the pier (z~5.5), sloping down onto debris.
    # stepped boxes approximate the tilt; a confined pocket forms beneath (over the leak).
    steps = [(4.0, 8.0, 5.2, 5.8), (8.0, 12.0, 4.2, 4.8), (12.0, 15.0, 2.6, 3.2), (15.0, 17.5, 1.0, 1.6)]
    for x0, x1, z0, z1 in steps:
        L.append(f"&OBST XB={x0:.1f},{x1:.1f},3.0,15.0,{z0:.1f},{z1:.1f}, SURF_ID='STRUCT' /")
    # debris pile where the deck fell
    L.append(f"&OBST XB=15.0,18.0,4.0,14.0,0.0,1.2, SURF_ID='STRUCT' /")

    # a couple of roadside buildings (urban context / obstacles)
    L.append(f"&OBST XB=24.0,30.0,0.5,5.0,0.0,13.0, SURF_ID='STRUCT' /")
    L.append(f"&OBST XB=22.0,28.0,13.0,17.5,0.0,10.0, SURF_ID='STRUCT' /")

    # ---- slices + isosurfaces ----
    L += [f"&SLCF PBY={LEAK_Y:.1f}, QUANTITY='VOLUME FRACTION', SPEC_ID='{GAS_SPEC}' /",   # _1 x-z conc
          f"&SLCF PBZ=1.5, QUANTITY='VOLUME FRACTION', SPEC_ID='{GAS_SPEC}' /",            # _2 x-y @head height
          f"&SLCF PBZ=4.0, QUANTITY='VOLUME FRACTION', SPEC_ID='{GAS_SPEC}' /",            # _3 x-y @under-deck
          f"&SLCF PBY={LEAK_Y:.1f}, QUANTITY='VELOCITY' /"]                             # _4 flow
    # 3D flammable envelope for Smokeview (LEL & UEL surfaces)
    L.append(f"&ISOF QUANTITY='VOLUME FRACTION', SPEC_ID='{GAS_SPEC}', VALUE={LEL},{UEL} /")
    # horizontal plane stack (z-levels) to reconstruct the 3D cloud for the city overlay
    if PLANES:
        for zc in [0.5, 2.0, 3.5, 5.0, 6.5, 8.0, 9.5, 11.0]:
            L.append(f"&SLCF PBZ={zc:.1f}, QUANTITY='VOLUME FRACTION', SPEC_ID='{GAS_SPEC}' /")

    # devices: methane % at a few points (accumulation under deck vs open)
    for tag, x, z in [("under_deck", 10.0, 3.5), ("plume", 10.0, 8.0),
                      ("street", 20.0, 1.5), ("pier_top", 3.0, 6.5)]:
        L.append(f"&DEVC ID='CH4_{tag}', QUANTITY='VOLUME FRACTION', SPEC_ID='{GAS_SPEC}', "
                 f"XYZ={x:.1f},{LEAK_Y:.1f},{z:.1f} /")
    L.append("&TAIL /")
    return "\n".join(L) + "\n", (nx, ny, nz)


def win_path(p: Path) -> str:
    s = str(p)
    return (s[5].upper() + ":" + s[6:].replace("/", "\\")) if s.startswith("/mnt/") else s


def run_fds(timeout_s=36000):
    bat = DECKS / f"_run_{CHID}.bat"
    bat.write_text(f'cd /d "{win_path(DECKS)}"\r\n'
                   f'call "{FDS_LOCAL_BAT}" -p 1 -o 4 {CHID}.fds\r\nexit\r\n')
    subprocess.run(["cmd.exe", "/c", win_path(bat)], timeout=timeout_s)


def main():
    global CHID, WIND, LEAK_MFLUX, PLANES, GAS_SPEC, LEL, UEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true"); ap.add_argument("--run", action="store_true")
    ap.add_argument("--wind", type=float, default=0.0)
    ap.add_argument("--mflux", type=float, default=None)
    ap.add_argument("--suffix", type=str, default="")
    ap.add_argument("--noplanes", action="store_true")
    ap.add_argument("--gas", choices=["METHANE","PROPANE","HYDROGEN"], default="METHANE")
    a = ap.parse_args()
    WIND = a.wind
    if a.mflux is not None: LEAK_MFLUX = a.mflux
    if a.suffix: CHID = f"{CHID}_{a.suffix}"
    if a.noplanes: PLANES = False
    GAS_SPEC = a.gas; LEL, UEL = GASPROP[GAS_SPEC][0], GASPROP[GAS_SPEC][1]
    DECKS.mkdir(parents=True, exist_ok=True)
    deck, ijk = build_deck()
    (DECKS / f"{CHID}.fds").write_text(deck)
    print(f"deck: {DECKS/(CHID+'.fds')}")
    print(f"domain {LX:.0f}x{LY:.0f}x{LZ:.0f} m  mesh {ijk} = {ijk[0]*ijk[1]*ijk[2]:,} cells  T_END={T_END:.0f}s")
    print(f"methane leak: {LEAK_W}x{LEAK_W} m @ ({LEAK_X},{LEAK_Y}), {LEAK_MFLUX} kg/m2/s; flammable {LEL*100:.0f}-{UEL*100:.0f}%")
    if a.run:
        run_fds()


if __name__ == "__main__":
    main()
