# -*- coding: utf-8 -*-
"""3개 시나리오 파라메트릭 수치 전량 추출 → 콘솔 표 + CSV/JSON(PPT·발표자료용)."""
from __future__ import annotations
import sys, csv, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from fds_slice import read_slice
OUT = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/수치")
OUT.mkdir(parents=True, exist_ok=True)


def read_devc(p):
    rows = list(csv.reader(open(p)))
    names = [c.strip().strip('"') for c in rows[1]]
    data = np.array([[float(x) for x in r] for r in rows[2:]])
    return names, data


def coupang():
    DK = ROOT / "datasets/coupang_icheon_fds/fds_decks"
    cases = [("d_base", "①기준(진화실패·단열재有·고밀도)"), ("d_supp", "②초기진화 성공(스프링클러)"),
             ("d_noins", "③가연성 단열재 제거"), ("d_low", "④저밀도 적재"),
             ("d_best", "⑤복합 최선(성공·단열재無·저밀도)")]
    rows = [["조건", "평균연기(soot×10⁻³)", "연기저감(%)", "단면평균온도(℃)", "최고온도(℃)"]]
    base = None
    for sfx, lab in cases:
        ps = DK / f"coupang_icheon_{sfx}_1_2.sf"; pt = DK / f"coupang_icheon_{sfx}_1_1.sf"
        if not ps.exists(): continue
        S = read_slice(ps)["data"][:, :, 0, :]; T = read_slice(pt)["data"][:, :, 0, :]
        k = len(S) - 1
        msoot = S[k].mean() * 1000; mtemp = T[k].mean(); tmax = T.max()
        if base is None: base = msoot
        red = 100 * (1 - msoot / base)
        rows.append([lab, f"{msoot:.2f}", f"{red:.0f}", f"{mtemp:.0f}", f"{tmax:.0f}"])
    return rows


def tunnel():
    DK = ROOT / "datasets/tunnel_soundbarrier_fds/fds_decks"
    cases = [("w00", "제연실패", 0), ("w25", "제연실패", 2.5), ("w50", "제연실패", 5),
             ("e00", "제연작동", 0), ("e25", "제연작동", 2.5), ("e50", "제연작동", 5)]
    rows = [["제연", "풍속(m/s)", "점유구역 포화(%)", "단면전체 포화(%)", "점유 soot(×10⁻³)", "가시거리(m)", "최고온도(℃)"]]
    for sfx, mode, w in cases:
        ps = DK / f"sgi_soundtunnel_{sfx}_1_2.sf"
        if not ps.exists(): continue
        D = read_slice(ps)["data"][:, :, 0, :]; ts = read_slice(ps)["times"]
        k = int(np.argmin(np.abs(np.array(ts) - 150)))
        fld = D[k]; nz = fld.shape[1]; occ = max(1, int(round(2.5 / 8.0 * nz)))
        sat = 100 * (fld[:, :occ] >= 1e-3).mean(); sat_all = 100 * (fld >= 1e-3).mean()
        soot = fld[:, :occ].mean() * 1000
        pt = DK / f"sgi_soundtunnel_{sfx}_1_1.sf"; tmax = read_slice(pt)["data"].max()
        pv = DK / f"sgi_soundtunnel_{sfx}_1_5.sf"
        vis = np.percentile(np.clip(read_slice(pv)["data"][min(k, read_slice(pv)["data"].shape[0]-1)], 0, 30), 50) if pv.exists() else np.nan
        rows.append([mode, w, f"{sat:.1f}", f"{sat_all:.1f}", f"{soot:.2f}", f"{vis:.1f}", f"{tmax:.0f}"])
    return rows


def gastype():
    DK = ROOT / "datasets/gasleak_bridge_fds/fds_decks"
    gases = [("gasleak_bridge", "메탄(도시가스)", 0.05, 0.15), ("gasleak_bridge_g_propane", "프로판(LPG)", 0.021, 0.095),
             ("gasleak_bridge_g_hydrogen", "수소", 0.04, 0.75)]
    rows = [["가스", "밀도특성", "인화한계(%)", "가연성구름(단면셀)", "최대농도(%)", "축적 위치"]]
    dens = {"메탄(도시가스)": "경량(상승)", "프로판(LPG)": "중량(바닥정체)", "수소": "초경량(급상승)"}
    loc = {"메탄(도시가스)": "상판하부+상승", "프로판(LPG)": "바닥(z<2.5m)", "수소": "광범위(전고)"}
    for pfx, lab, lel, uel in gases:
        ps = DK / f"{pfx}_1_1.sf"
        if not ps.exists(): continue
        V = read_slice(ps)["data"][:, :, 0, :]; k = len(V) - 1
        flam = int(((V[k] >= lel) & (V[k] <= uel)).sum()); cmax = V[k].max() * 100
        rows.append([lab, dens[lab], f"{lel*100:.1f}–{uel*100:.0f}", f"{flam}", f"{cmax:.1f}", loc[lab]])
    return rows


def gasmatrix():
    DK = ROOT / "datasets/gasleak_bridge_fds/fds_decks"
    MF = [0.4, 1.0, 2.0, 3.5]; WD = [0, 2, 4, 6]
    rows = [["파단\\바람"] + [f"{w} m/s" for w in WD]]
    for i, mf in enumerate(MF, 1):
        row = [f"{mf} kg/m²s"]
        for w in WD:
            p = DK / f"gasleak_bridge_f{i}_w{w}_1_1.sf"
            if p.exists():
                V = read_slice(p)["data"][:, :, 0, :]; k = len(V) - 1
                row.append(str(int(((V[k] >= 0.05) & (V[k] <= 0.15)).sum())))
            else:
                row.append("-")
        rows.append(row)
    return rows


def pr(title, rows):
    print(f"\n### {title}")
    w = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for ri, r in enumerate(rows):
        print("  " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))
        if ri == 0: print("  " + "-+-".join("-" * w[i] for i in range(len(r))))


def main():
    allt = {"D_물류창고": coupang(), "E_터널": tunnel(), "가스종류": gastype(), "가스매트릭스": gasmatrix()}
    for k, v in allt.items():
        pr(k, v)
        with open(OUT / f"{k}.csv", "w", newline="") as f:
            csv.writer(f).writerows(v)
    json.dump(allt, open(OUT / "all_numbers.json", "w"), ensure_ascii=False, indent=2)
    print(f"\n저장: {OUT} (CSV 4종 + all_numbers.json)")
    return allt


if __name__ == "__main__":
    main()
