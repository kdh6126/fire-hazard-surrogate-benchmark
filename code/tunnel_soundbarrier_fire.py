# -*- coding: utf-8 -*-
"""Second Gyeongin Expressway soundproof-tunnel fire (2022-12-29) — FDS reconstruction.

Reproduces the documented hazard chain:
  [D] vehicle fire (a waste truck) ->
  [D] combustible PMMA soundproof-panel (bang-eum) cladding spread along the tunnel ->
  [F] smoke-control / ventilation failure (no mechanical extraction) ->
  [S] smoke accumulation in the closed soundproof tunnel.

Representative arched soundproof tunnel (horseshoe section, PMMA cladding on side walls
and arch, open at both ends). The truck fire ignites the PMMA panels, which ignite in
sequence outward from the fire (fast flame spread ~0.8 m/s, as PMMA does), while smoke
accumulates under the closed arch with only natural end venting.

  python code/tunnel_soundbarrier_fire.py --build [--run]
"""
from __future__ import annotations
import argparse, math, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "datasets" / "tunnel_soundbarrier_fds"
DECKS = D / "fds_decks"
FDS_LOCAL_BAT = r"C:\Program Files\firemodels\FDS6\bin\fds_local.bat"
CHID = "sgi_soundtunnel"

# geometry (m)
LX = 140.0        # tunnel length (representative section; real tunnel 830 m, ~600 m burned)
LY = 10.0         # width (carriageway + shoulders)
DX = 0.50
WALL_H = 3.0      # vertical side-wall height
R = LY / 2.0      # arch radius
LZ = WALL_H + R   # crown height = 8.0
YC = LY / 2.0
T_END = 300.0
WIND = 0.0        # longitudinal wind supply at XMIN (m/s); 0 = natural (open end)
EXHAUST = False   # 제연 작동: crown smoke-exhaust slot along the arch

# vehicle (waste truck) fire
FIRE_X = 49.0
TRUCK_L, TRUCK_W, TRUCK_H = 8.0, 2.4, 2.8
TRUCK_HRR_MW = 12.0
TRUCK_RISE = 50.0

# PMMA cladding panels along the tunnel
PANEL_LEN = 10.0
SPREAD = 0.8              # flame-spread speed along cladding (m/s)
CLAD_START = 45.0        # time the truck fire ignites the adjacent cladding
HRRPUA_PMMA = 300.0
GROW = 15.0


def ramp(rid, t_ign):
    pts = [(0.0, 0.0)]
    if t_ign > 0.0:
        pts.append((t_ign, 0.0))
    tf = min(t_ign + GROW, T_END)
    pts.append((tf, 1.0))
    if T_END > tf + 0.5:
        pts.append((T_END, 1.0))
    return [f"&RAMP ID='{rid}', T={t:.0f}, F={f:.1f} /" for t, f in pts]


BURN = 55.0      # panel peak-burn duration before burnout
DECAY = 45.0


def clad_ign(xc):
    return CLAD_START + abs(xc - FIRE_X) / SPREAD


def clad_ramp(rid, t_ign):
    # traveling fire front: ignite -> grow -> peak-burn -> burn out
    pts = [(0.0, 0.0)]
    if t_ign > 0.0:
        pts.append((t_ign, 0.0))
    seq = [(t_ign + GROW, 1.0), (t_ign + GROW + BURN, 1.0),
           (t_ign + GROW + BURN + DECAY, 0.06)]
    for t, f in seq:
        if t < T_END:
            pts.append((t, f))
    pts.append((T_END, pts[-1][1] if pts[-1][0] >= T_END - 0.5 else 0.06))
    # ensure strictly increasing T
    out = [pts[0]]
    for t, f in pts[1:]:
        if t > out[-1][0] + 0.4:
            out.append((t, f))
    return [f"&RAMP ID='{rid}', T={t:.0f}, F={f:.2f} /" for t, f in out]


def build_deck():
    nx, ny, nz = round(LX/DX), round(LY/DX), round(LZ/DX)
    npan = int(round(LX / PANEL_LEN))
    hrrpua_truck = (TRUCK_HRR_MW * 1000.0) / (TRUCK_L * TRUCK_W)
    L = [f"&HEAD CHID='{CHID}', TITLE='Second Gyeongin soundproof-tunnel fire (2022) - representative reconstruction' /",
         f"&MESH IJK={nx},{ny},{nz}, XB=0.0,{LX:.1f},0.0,{LY:.1f},0.0,{LZ:.2f} /",
         f"&TIME T_END={T_END:.0f} /", "&MISC TMPA=5. /",
         "&DUMP DT_SLCF=2.5, DT_DEVC=2.5, SMOKE3D=.TRUE. /",
         "&REAC FUEL='PROPANE', SOOT_YIELD=0.13, CO_YIELD=0.02 /",
         "&MATL ID='CONCRETE', CONDUCTIVITY=1.6, SPECIFIC_HEAT=0.88, DENSITY=2300., EMISSIVITY=0.9 /",
         "&MATL ID='PMMA', CONDUCTIVITY=0.20, SPECIFIC_HEAT=1.42, DENSITY=1190., EMISSIVITY=0.9 /",
         "&SURF ID='ROAD', MATL_ID='CONCRETE', THICKNESS=0.30, COLOR='GRAY 30' /"]

    # per-panel PMMA cladding burner surfaces (staggered ignition -> spread outward from fire)
    for p in range(npan):
        xc = (p + 0.5) * PANEL_LEN
        pid = f"P{p:02d}"
        L.append(f"&SURF ID='{pid}', HRRPUA={HRRPUA_PMMA:.0f}, RAMP_Q='q{pid}', "
                 f"MATL_ID='PMMA', THICKNESS=0.02, COLOR='CYAN' /")
        L += clad_ramp(f"q{pid}", clad_ign(xc))
    # truck fire surface (rises over TRUCK_RISE, then steady)
    L.append(f"&SURF ID='TRUCK', HRRPUA={hrrpua_truck:.0f}, RAMP_Q='qtruck', COLOR='RED' /")
    L += [f"&RAMP ID='qtruck', T=0.0, F=0.0 /", f"&RAMP ID='qtruck', T={TRUCK_RISE:.0f}, F=1.0 /",
          f"&RAMP ID='qtruck', T={T_END:.0f}, F=1.0 /"]

    # ends: XMAX open; XMIN either open (natural) or a longitudinal wind supply
    if WIND > 0.0:
        L.append(f"&SURF ID='WIND', VEL={WIND:.2f}, TMP_FRONT=5. /")
        L.append("&VENT MB='XMIN', SURF_ID='WIND' /")
    else:
        L.append("&VENT MB='XMIN', SURF_ID='OPEN' /")
    L += ["&VENT MB='XMAX', SURF_ID='OPEN' /", "&VENT MB='ZMIN', SURF_ID='ROAD' /"]
    if EXHAUST:      # 제연·배연: 크라운 배연구가 대기로 개방(상부 개방)
        L.append("&VENT MB='ZMAX', SURF_ID='OPEN' /")

    # PMMA side walls (vertical, z 0..WALL_H) as per-panel VENT patches on YMIN and YMAX
    for p in range(npan):
        x0, x1 = p * PANEL_LEN, (p + 1) * PANEL_LEN
        pid = f"P{p:02d}"
        L.append(f"&VENT XB={x0:.1f},{x1:.1f},0.0,0.0,0.0,{WALL_H:.2f}, SURF_ID='{pid}' /")
        L.append(f"&VENT XB={x0:.1f},{x1:.1f},{LY:.1f},{LY:.1f},0.0,{WALL_H:.2f}, SURF_ID='{pid}' /")

    # PMMA arch (horseshoe) built from stepped OBST, segmented per panel in x
    nb = int(round((LZ - WALL_H) / DX))
    for p in range(npan):
        x0, x1 = p * PANEL_LEN, (p + 1) * PANEL_LEN
        pid = f"P{p:02d}"
        for b in range(nb):
            zlo = WALL_H + b * DX; zhi = min(zlo + DX, LZ); zc = (zlo + zhi) / 2
            hw = math.sqrt(max(R**2 - (zc - WALL_H)**2, 0.0))
            le, re = YC - hw, YC + hw
            if EXHAUST and zc > LZ - 2.0:      # 제연 배연 리지벤트(크라운 개방→대기)
                le = min(le, YC - 1.0); re = max(re, YC + 1.0)
            if le > DX / 2:
                L.append(f"&OBST XB={x0:.1f},{x1:.1f},0.0,{le:.2f},{zlo:.2f},{zhi:.2f}, SURF_ID='{pid}' /")
            if re < LY - DX / 2:
                L.append(f"&OBST XB={x0:.1f},{x1:.1f},{re:.2f},{LY:.1f},{zlo:.2f},{zhi:.2f}, SURF_ID='{pid}' /")

    # waste truck (burner on top + sides)
    tx0, tx1 = FIRE_X - TRUCK_L/2, FIRE_X + TRUCK_L/2
    L.append(f"&OBST XB={tx0:.1f},{tx1:.1f},{YC-TRUCK_W/2:.2f},{YC+TRUCK_W/2:.2f},0.0,{TRUCK_H:.2f}, "
             f"SURF_IDS='TRUCK','TRUCK','INERT' /")

    # slices: longitudinal section (temp+smoke) + ceiling smoke plan + fire
    zc_slice = WALL_H + R * 0.7
    L += [f"&SLCF PBY={YC:.1f}, QUANTITY='TEMPERATURE' /",
          f"&SLCF PBY={YC:.1f}, QUANTITY='MASS FRACTION', SPEC_ID='SOOT' /",
          f"&SLCF PBZ={zc_slice:.2f}, QUANTITY='MASS FRACTION', SPEC_ID='SOOT' /",
          f"&SLCF PBY={YC:.1f}, QUANTITY='HRRPUV' /",
          f"&SLCF PBZ=1.8, QUANTITY='VISIBILITY' /",
          f"&SLCF PBY={YC:.1f}, QUANTITY='VOLUME FRACTION', SPEC_ID='CARBON MONOXIDE' /"]
    L += ["&ISOF QUANTITY='TEMPERATURE', VALUE=300.,600. /"]
    # ceiling temperature devices along the tunnel (spread timing)
    for x in range(10, int(LX), 10):
        L.append(f"&DEVC ID='T_{x:03d}', QUANTITY='TEMPERATURE', XYZ={float(x):.1f},{YC:.1f},{LZ-0.6:.2f} /")
    L.append("&TAIL /")
    return "\n".join(L) + "\n", (nx, ny, nz), npan


def win_path(p: Path) -> str:
    s = str(p)
    return (s[5].upper() + ":" + s[6:].replace("/", "\\")) if s.startswith("/mnt/") else s


def run_fds(timeout_s=36000):
    bat = DECKS / f"_run_{CHID}.bat"
    bat.write_text(f'cd /d "{win_path(DECKS)}"\r\n'
                   f'call "{FDS_LOCAL_BAT}" -p 1 -o 4 {CHID}.fds\r\nexit\r\n')
    subprocess.run(["cmd.exe", "/c", win_path(bat)], timeout=timeout_s)


def main():
    global CHID, DX, T_END, WIND, EXHAUST
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true"); ap.add_argument("--run", action="store_true")
    ap.add_argument("--wind", type=float, default=0.0)
    ap.add_argument("--dx", type=float, default=None)
    ap.add_argument("--tend", type=float, default=None)
    ap.add_argument("--suffix", type=str, default="")
    ap.add_argument("--exhaust", action="store_true")
    a = ap.parse_args()
    WIND = a.wind
    EXHAUST = a.exhaust
    if a.dx: DX = a.dx
    if a.tend: T_END = a.tend
    if a.suffix: CHID = f"{CHID}_{a.suffix}"
    DECKS.mkdir(parents=True, exist_ok=True)
    deck, ijk, npan = build_deck()
    (DECKS / f"{CHID}.fds").write_text(deck)
    print(f"deck: {DECKS/(CHID+'.fds')}")
    print(f"tunnel {LX:.0f}x{LY:.0f}x{LZ:.0f} m  mesh {ijk} = {ijk[0]*ijk[1]*ijk[2]:,} cells  "
          f"{npan} PMMA panels  T_END={T_END:.0f}s")
    print(f"cladding spread: ignites at fire (t={CLAD_START:.0f}s), {SPREAD:.1f} m/s outward -> "
          f"far end at t={clad_ign(LX):.0f}s")
    if a.run:
        run_fds()


if __name__ == "__main__":
    main()
