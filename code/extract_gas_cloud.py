# -*- coding: utf-8 -*-
"""Reconstruct a 3D methane cloud from the FDS horizontal-plane stack and export a
compact JSON (voxel list per frame) for embedding into the city3d viewer.

  python code/extract_gas_cloud.py [suffix]   # default suffix 'gcity'
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from fds_slice import read_slice

DK = ROOT / "datasets" / "gasleak_bridge_fds" / "fds_decks"
ZLEV = [0.5, 2.0, 3.5, 5.0, 6.5, 8.0, 9.5, 11.0]     # z-plane slice heights (match deck _1_5.._1_12)
LEAK = [10.0, 9.0]
DX = 0.5
THRESH = 0.02        # min volume fraction to store (2%)
NFRAMES = 14
STRIDE = 2           # downsample x,y by this


def main():
    suffix = sys.argv[1] if len(sys.argv) > 1 else "gcity"
    chid = f"gasleak_bridge_{suffix}"
    # z-plane slices are _1_5 .. _1_12 (after _1..4)
    planes = []
    for i, z in enumerate(ZLEV):
        p = DK / f"{chid}_1_{5+i}.sf"
        if not p.exists():
            print("missing", p.name); return
        s = read_slice(p)
        planes.append(s["data"][:, :, :, 0])   # (nt, nx, ny)
    times = read_slice(DK / f"{chid}_1_5.sf")["times"]
    nt = min(len(times), *[len(times)])
    nx, ny = planes[0].shape[1], planes[0].shape[2]
    print(f"{chid}: nt={len(times)} grid {nx}x{ny}x{len(ZLEV)}  t_end={times[-1]:.0f}s")

    ks = np.linspace(0, len(times) - 1, min(NFRAMES, len(times))).astype(int)
    frames = []
    for k in ks:
        vox = []
        for iz, z in enumerate(ZLEV):
            field = planes[iz][k]           # (nx, ny)
            for ix in range(0, nx, STRIDE):
                for iy in range(0, ny, STRIDE):
                    c = float(field[ix, iy])
                    if c >= THRESH:
                        # position in metres (cell center), concentration quantized 0..255
                        vox.append([round(ix * DX, 1), round(iy * DX, 1), z,
                                    int(min(255, round(c / 0.30 * 255)))])
        frames.append(vox)
    out = {
        "leak": LEAK, "dx": DX, "zlev": ZLEV,
        "cmax": 0.30, "lel": 0.05, "uel": 0.15,
        "times": [round(float(times[k]), 1) for k in ks],
        "domain": [nx * DX, ny * DX, ZLEV[-1] + 1],
        "frames": frames,
    }
    js = json.dumps(out, separators=(",", ":"))
    outp = ROOT / "datasets" / "gasleak_bridge_fds" / "gas_cloud.json"
    outp.write_text(js)
    print(f"saved {outp}  ({len(js)/1024:.0f} KB, {sum(len(f) for f in frames)} voxels total, {len(frames)} frames)")


if __name__ == "__main__":
    main()
