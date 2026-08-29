# -*- coding: utf-8 -*-
"""real_fire_ext1000(fire_1001~2000)을 real_fire_1000(fire_0001~1000)에 병합 → 2000개.
ID 충돌 없음(additive). 원본 시계열 파일은 건드리지 않고 신규만 복사.
작은 매니페스트(scenarios.json, 라벨 2종)는 병합 전 백업.
  python code/merge_ext_into_fire1000.py
"""
from __future__ import annotations
import json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DST = ROOT / "datasets" / "real_fire_1000"
SRC = ROOT / "datasets" / "real_fire_ext1000"
BAK = ROOT / "datasets" / "_backup_fire1000_manifests"


def load(p):
    return json.load(p.open())


def save(p, o):
    json.dump(o, p.open("w"), ensure_ascii=False)


def merge_labels(dst_p, src_p):
    d = load(dst_p); s = load(src_p)
    have = {r["scenario_id"] for r in d["scenarios"]}
    add = [r for r in s["scenarios"] if r["scenario_id"] not in have]
    d["scenarios"].extend(add)
    if isinstance(d.get("summary"), dict):
        d["summary"]["count"] = len(d["scenarios"])
    save(dst_p, d)
    return len(add), len(d["scenarios"])


def main():
    BAK.mkdir(parents=True, exist_ok=True)
    # 1) 백업 (매니페스트만)
    for rel in ["scenarios.json", "structural_calibrated/fire_gt_labels.json", "structural/fire_gt_labels.json"]:
        src = DST / rel
        if src.exists():
            dest = BAK / rel.replace("/", "__"); shutil.copy2(src, dest)
    print("백업 완료 ->", BAK)

    # 2) scenarios.json 병합
    ds = load(DST / "scenarios.json"); ss = load(SRC / "scenarios.json")
    have = {r["scenario_id"] for r in ds}
    add = [r for r in ss if r["scenario_id"] not in have]
    ds.extend(add); save(DST / "scenarios.json", ds)
    print(f"scenarios.json: +{len(add)} -> {len(ds)}")

    # 3) 라벨 2종 병합
    for sub in ["structural_calibrated", "structural"]:
        n_add, n_tot = merge_labels(DST / sub / "fire_gt_labels.json", SRC / sub / "fire_gt_labels.json")
        print(f"{sub}/fire_gt_labels.json: +{n_add} -> {n_tot}")

    # 4) 시계열 복사 (신규만)
    cp = 0
    dst_ts = DST / "compartment_timeseries"
    for p in sorted((SRC / "compartment_timeseries").glob("fire_*.json")):
        tgt = dst_ts / p.name
        if not tgt.exists():
            shutil.copy2(p, tgt); cp += 1
    print(f"compartment_timeseries: +{cp} -> {len(list(dst_ts.glob('fire_*.json')))}")

    # 5) cfast_decks 복사 (있으면, 신규만)
    sd = SRC / "cfast_decks"; dd = DST / "cfast_decks"
    if sd.exists() and dd.exists():
        cp = 0
        for p in sorted(sd.glob("*")):
            tgt = dd / p.name
            if p.is_file() and not tgt.exists():
                shutil.copy2(p, tgt); cp += 1
        print(f"cfast_decks: +{cp}")

    print("병합 완료.")


if __name__ == "__main__":
    main()
