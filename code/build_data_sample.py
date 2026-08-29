# -*- coding: utf-8 -*-
"""제출용 최소 샘플 데이터 패키지 조립 (docs/Forecasting_MDPI/data_sample/).
실제 프로젝트 데이터에서 대표 샘플을 추려 CSV/README로 구성."""
from __future__ import annotations
import json, csv
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIRE = ROOT / "datasets" / "real_fire_1000"
OUT = ROOT / "docs" / "Forecasting_MDPI" / "data_sample"
(OUT / "fire_scenarios_sample").mkdir(parents=True, exist_ok=True)
(OUT / "results").mkdir(parents=True, exist_ok=True)
CAL = 2.23  # fire-room calibration factor

# ---- 1. 대표 시나리오 10개 선정 (첨두온도 다양하게) ----
scen = json.load((FIRE / "scenarios.json").open())
scen = scen if isinstance(scen, list) else list(scen.values())
grades = {r["scenario_id"]: r for r in
          json.load((FIRE / "structural_calibrated" / "fire_timewise_grades.json").open())["scenarios"]}

cand = []
for s in scen:
    sid = s["scenario_id"]
    p = FIRE / "compartment_timeseries" / f"{sid}.json"
    if not p.exists() or sid not in grades:
        continue
    d = json.load(p.open()); key = f"R{s['fire_floor']}_{s['fire_comp']}"
    if key not in d["compartments"]:
        continue
    ult = np.array(d["compartments"][key]["ult"], float)
    peak = float(np.clip(20 + (ult.max() - 20) * CAL, 20, 1300))
    cand.append((sid, s, d, key, peak))
cand.sort(key=lambda x: x[4])
# 첨두 분포에서 균등하게 10개
idx = np.linspace(0, len(cand) - 1, 10).astype(int)
picked = [cand[i] for i in idx]

meta_rows = []
for sid, s, d, key, peak in picked:
    t = np.array(d["times_s"], float)
    ult = np.array(d["compartments"][key]["ult"], float)
    Tcal = np.clip(20 + (ult - 20) * CAL, 20, 1300)
    # 시계열 CSV
    with (OUT / "fire_scenarios_sample" / f"{sid}.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["time_s", "fire_room_temp_C_calibrated"])
        for ti, Ti in zip(t, Tcal):
            w.writerow([round(float(ti), 1), round(float(Ti), 2)])
    g = grades[sid]
    meta_rows.append({
        "scenario_id": sid, "floors": s["floors"], "floor_area_m2": s["floor_area_m2"],
        "opening_ratio": s["opening_ratio"], "fire_floor": s["fire_floor"],
        "hrr_peak_kw": s["hrr_peak_kw"], "peak_temp_C": round(peak, 1),
        "damage_grade_temperature": g.get("final_A"),
        "damage_grade_structural": g.get("final_B_residual"),
    })
pd.DataFrame(meta_rows).to_csv(OUT / "scenario_metadata.csv", index=False)
print(f"시나리오 샘플 {len(picked)}개 + metadata 저장")

# ---- 2. FDS vs CFAST 보정 데이터 ----
fc = ROOT / "datasets" / "fire_fds_paper" / "fds_vs_cfast.json"
if fc.exists():
    j = json.load(fc.open())
    with (OUT / "fds_vs_cfast_calibration.json").open("w") as f:
        json.dump(j, f, indent=2)
    print("FDS/CFAST 보정 데이터 저장")

# ---- 3. 핵심 결과 표 (xlsx -> CSV) ----
key_results = {
    "master_comparison.xlsx": "results/master_comparison_all_models.csv",
    "multiseed_cd.xlsx": "results/cdpinn_and_external_multiseed.csv",
    "modern_ood.xlsx": "results/modern_backbones_and_ood.csv",
    "classical_benchmarks.xlsx": "results/classical_benchmarks.csv",
}
for xl, out_csv in key_results.items():
    p = ROOT / "docs" / xl
    if p.exists():
        try:
            df = pd.read_excel(p)
            df.to_csv(OUT / out_csv, index=False); print(f"결과표 {xl} -> {out_csv}")
        except Exception as e:
            print(f"  skip {xl}: {e}")

# ---- 4. README ----
readme = """# Sample Data: Simulator-Grounded Fire Hazard-State and Damage Forecasting

This package provides a minimal, representative sample of the data and results
supporting the manuscript. The full dataset (2,000 simulated scenarios, FDS/CFAST
decks, OpenSees models, and all experiment scripts) is available on request from the
corresponding author.

## Contents

- `fire_scenarios_sample/` : 10 representative fire-room temperature time-series
  (CSV: time_s, fire_room_temp_C_calibrated), spanning the corpus peak-temperature
  range. These are the hazard-state trajectories forecast in the benchmark.
- `scenario_metadata.csv` : building/fire parameters and final damage grades
  (temperature-based and structural) for the 10 sample scenarios.
  Damage grades: 0 = normal, 1 = damage, 2 = high-risk.
- `fds_vs_cfast_calibration.json` : FDS vs. CFAST upper-layer temperature data and
  the fire-room calibration factor (k = 2.39) used to build the low-cost corpus.
- `results/` : key experiment result tables (CSV) reproduced from the manuscript:
  - `master_comparison_all_models.csv` : all forecasters, one protocol (nRMSE).
  - `cdpinn_and_external_multiseed.csv` : CD-PINN vs. baselines, in-distribution and
    external real-fire nRMSE (mean +/- s.d. over 5 seeds).
  - `modern_backbones_and_ood.csv` : modern physics backbones and OOD robustness.
  - `classical_benchmarks.csv` : classical baseline nRMSE.

## External real-fire data

The external validation uses the public UL FSRI 2018 compartment-fire dataset
(Willi et al., Data in Brief 47:108934, 2023), openly available at
https://github.com/ulfsri/fsri-compartments-2018 (not redistributed here).

## Units / conventions

- Temperatures in degrees Celsius; time in seconds.
- Fire-room temperature is the FDS-calibrated CFAST upper-layer temperature.
- Forecast error is normalized RMSE (nRMSE) over the unobserved horizon.
"""
(OUT / "README.md").write_text(readme)
print("README.md 저장")
print("\n패키지 위치:", OUT)
