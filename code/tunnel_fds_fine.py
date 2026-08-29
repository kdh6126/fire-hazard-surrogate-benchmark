# -*- coding: utf-8 -*-
"""② 아치 터널 FDS 정밀(격자 0.25m) 단일 케이스 — 매끄러운 아치 단면.
  python code/tunnel_fds_fine.py --run
"""
from __future__ import annotations
import argparse, subprocess, json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tunnel_fds_smoke as TS

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "datasets" / "tunnel_fds_fine"; DK = D / "fds_decks"
FDS_LOCAL_BAT = r"C:\Program Files\firemodels\FDS6\bin\fds_local.bat"


def win_path(p: Path) -> str:
    sp = str(p.resolve())
    return (sp[5].upper() + ":" + sp[6:].replace("/", "\\")) if sp.startswith("/mnt/") else sp


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", action="store_true")
    a = ap.parse_args(); DK.mkdir(parents=True, exist_ok=True)
    # 50MW 케이스, 0.25m, 길이 60m·t_end 120s (정밀 but 비용 절감)
    s = {"scenario_id": "fine_001", "length_m": 60.0, "width_m": 8.0, "wall_h_m": 2.5,
         "hrr_mw": 50.0, "vent_ms": 2.0, "fire_pos_m": 30.0, "cell_m": 0.25, "rise_s": 60.0, "t_end_s": 120.0}
    deck, Lz = TS.render_deck(s)
    (DK / "fine_001.fds").write_text(deck)
    (D / "scenarios.json").write_text(json.dumps([s], indent=2))
    nx = int(60 / 0.25); ny = int(8 / 0.25); nz = int(Lz / 0.25)
    print(f"wrote fine deck: 0.25m, cells {nx}x{ny}x{nz}={nx*ny*nz}", flush=True)
    if not a.run:
        return
    bat = DK / "_run_fine.bat"
    bat.write_text(f'@echo off\r\ncd /d {win_path(DK)}\r\n'
                   f'call "{FDS_LOCAL_BAT}" -p 1 -o 8 fine_001.fds\r\nexit\r\n')
    print("running fine FDS (0.25m)...", flush=True)
    try:
        subprocess.run(["cmd.exe", "/c", win_path(bat)], timeout=9000,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try: bat.unlink()
        except OSError: pass
    print("OK" if (DK / "fine_001_devc.csv").exists() else "MISS", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
