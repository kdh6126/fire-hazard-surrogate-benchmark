# -*- coding: utf-8 -*-
"""Gas-leak parametric comparison figures: wind (0/2/4 m/s) and leak rate (0.5/1.5/3.0)."""
from __future__ import annotations
import sys, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p):
        _fm.fontManager.addfont(_p); plt.rcParams["font.family"] = _fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
from matplotlib import colors
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from fds_slice import read_slice
DK = ROOT / "datasets" / "gasleak_bridge_fds" / "fds_decks"
OUT = ROOT / "datasets" / "gasleak_bridge_fds" / "viz"; OUT.mkdir(parents=True, exist_ok=True)
LX, LZ = 36.0, 15.0
LEL, UEL = 0.05, 0.15
STEPS = [(4.0, 8.0, 5.2, 5.8), (8.0, 12.0, 4.2, 4.8), (12.0, 15.0, 2.6, 3.2), (15.0, 17.5, 1.0, 1.6)]
GAS = colors.LinearSegmentedColormap.from_list(
    "gas", [(0, (1, 1, 1, 0)), (0.15, (0.6, 0.85, 0.95, 0.6)), (0.5, (0.2, 0.55, 0.8, 0.85)), (1.0, (0.1, 0.2, 0.5, 0.95))])


def sect(sf, t_target=100.0):
    s = read_slice(sf); d = s["data"][:, :, 0, :].transpose(0, 2, 1)
    k = int(np.argmin(np.abs(s["times"] - min(t_target, s["times"][-1]))))
    return d[k], s["times"][k]


def struct(ax):
    ax.add_patch(Rectangle((0, 0), LX, 0.15, color="#333"))
    ax.add_patch(Rectangle((2.5, 0), 1.0, 6.0, color="#888"))
    for x0, x1, z0, z1 in STEPS: ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, color="#999"))
    ax.add_patch(Rectangle((15, 0), 3, 1.2, color="#777"))
    ax.add_patch(Rectangle((24, 0), 6, 13, color="#bbb"))
    ax.plot([10], [0.5], "r^", ms=8)


def flam(ax, field):
    m = np.where((field >= LEL) & (field <= UEL), 1.0, np.nan)
    ax.imshow(m, extent=[0, LX, 0, LZ], origin="lower", aspect="auto",
              cmap=colors.ListedColormap(["#e11"]), alpha=0.55, interpolation="nearest", vmin=0, vmax=1)


def comparison(cases, title, fname, wind=False):
    avail = [(lab, sf) for lab, sf in cases if sf.exists()]
    if len(avail) < 2:
        print(fname, "not enough:", [a[0] for a in avail]); return False
    fields = [(lab,) + sect(sf) for lab, sf in avail]
    cmax = max(max(float(np.percentile(f, 99.5)) for _, f, _ in fields), 0.18)
    Cn = colors.Normalize(0, cmax)
    n = len(fields)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.2 * n + 1.2), gridspec_kw={"hspace": 0.5})
    if n == 1: axes = [axes]
    for ax, (lab, F, tk) in zip(axes, fields):
        im = ax.imshow(F, extent=[0, LX, 0, LZ], origin="lower", aspect="auto", cmap=GAS,
                       norm=Cn, interpolation="bilinear")
        flam(ax, F); struct(ax)
        ax.set_title(f"{lab}   (t={tk:.0f} s)", fontsize=10, loc="left")
        ax.set_ylabel("z (m)"); ax.set_xlim(0, LX); ax.set_ylim(0, LZ)
        if wind and "0" not in lab.split("=")[-1][:3]:
            ax.annotate("", xy=(9, 13.5), xytext=(1, 13.5), arrowprops=dict(arrowstyle="-|>", color="#06c", lw=2))
    axes[-1].set_xlabel("x (m)")
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01, label="CH$_4$")
    fig.suptitle(title + "  (빨강 = 인화성 5–15%)", fontsize=13, fontweight="bold")
    for p in (OUT / fname,):
        fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig); print("saved", fname, "cases:", [a[0] for a in avail])
    return True


def main():
    base = DK / "gasleak_bridge_1_1.sf"    # wind0 / mflux1.5 baseline
    comparison([("풍속 = 0 m/s (무풍)", base),
                ("풍속 = 2 m/s", DK / "gasleak_bridge_gw2_1_1.sf"),
                ("풍속 = 4 m/s", DK / "gasleak_bridge_gw4_1_1.sf")],
               "가스 누출 — 종방향 바람 민감도", "param_gas_wind.png", wind=True)
    comparison([("누출률 = 0.5 kg/m²/s", DK / "gasleak_bridge_gm05_1_1.sf"),
                ("누출률 = 1.5 kg/m²/s", base),
                ("누출률 = 3.0 kg/m²/s", DK / "gasleak_bridge_gm30_1_1.sf")],
               "가스 누출 — 누출률 민감도", "param_gas_mflux.png")


if __name__ == "__main__":
    main()
