"""1-D transient heat conduction through the RC section (FTMI-lite heat-transfer
intermediate).  Replaces the empirical 'apply gas temperature directly + x2.23'
shortcut with the physics of the missing step in the standard chain:

    FDS/CFAST gas temperature  ->  [HEAT TRANSFER]  ->  rebar/section temperature  ->  OpenSees

The exposed concrete face sees convective + radiative heat flux from the fire
gas; heat conducts through the cover so the rebar lags and peaks LOWER than the
gas for short fires, and approaches the gas for prolonged ones.  This is exactly
what FTMI/SAFIR compute; here it is a compact 1-D backward-Euler solver.

Governing:  rho*c dT/dt = d/dx(k dT/dx)
Exposed face flux:  q'' = h_c (T_g - T_s) + eps*sigma((T_g+273)^4 - (T_s+273)^4)
Far face: adiabatic (symmetry of a fire-exposed member).

  python code/fire_heat_conduction.py --demo        # ISO-834 + gas-vs-rebar lag
"""

from __future__ import annotations
import argparse
import numpy as np

SIGMA = 5.67e-8


def rebar_temperature(gas_T, times_s, thickness=0.15, cover=0.04, nx=30,
                      k=1.6, rho=2300.0, cp=1000.0, h_c=25.0, eps=0.7, T0=20.0):
    """Return the temperature at rebar depth (= cover) given a gas-temperature
    time series.  Constant EC2-style concrete properties (cp inflated to ~1000
    to lump in moisture).  Backward-Euler implicit, tridiagonal solve."""
    gas_T = np.asarray(gas_T, float); times_s = np.asarray(times_s, float)
    dx = thickness / (nx - 1)
    x = np.linspace(0, thickness, nx)
    j_reb = int(round(cover / dx))
    alpha = k / (rho * cp)
    T = np.full(nx, T0)
    out = []
    for i in range(len(times_s)):
        if i == 0:
            out.append(T[j_reb]); continue
        dt = times_s[i] - times_s[i - 1]
        Tg = gas_T[i]
        r = alpha * dt / dx ** 2
        # implicit interior: -r T[j-1] + (1+2r) T[j] - r T[j+1] = T_old[j]
        a = np.full(nx, -r); b = np.full(nx, 1 + 2 * r); c = np.full(nx, -r)
        d = T.copy()
        # exposed face (j=0): linearised radiative+convective Robin BC via ghost node
        Ts = T[0]
        hr = eps * SIGMA * ((Tg + 273.15) ** 2 + (Ts + 273.15) ** 2) * ((Tg + 273.15) + (Ts + 273.15))
        hh = h_c + hr
        # node 0 energy balance: (rho cp dx/2) dT0/dt = hh(Tg-T0) - k(T0-T1)/dx
        b[0] = 1 + 2 * r + 2 * r * hh * dx / k
        c[0] = -2 * r
        d[0] = T[0] + 2 * r * hh * dx / k * Tg
        # far face (insulated): T[nx-1] mirror
        a[-1] = -2 * r; b[-1] = 1 + 2 * r
        # Thomas algorithm
        for j in range(1, nx):
            w = a[j] / b[j - 1]; b[j] -= w * c[j - 1]; d[j] -= w * d[j - 1]
        T[-1] = d[-1] / b[-1]
        for j in range(nx - 2, -1, -1):
            T[j] = (d[j] - c[j] * T[j + 1]) / b[j]
        T = np.clip(T, T0, 1300.0)
        out.append(T[j_reb])
    return np.array(out)


def conduction_field(gas_T, times_s, thickness=0.15, nx=6, k=1.6, rho=2300.0,
                     cp=1000.0, h_c=25.0, eps=0.7, T0=20.0):
    """Full through-section temperature field T(x,t) (ntime, nx) — the 'heat
    diffusion' columns at nx depths, driven by the gas temperature."""
    gas_T = np.asarray(gas_T, float); times_s = np.asarray(times_s, float)
    dx = thickness / (nx - 1); alpha = k / (rho * cp)
    T = np.full(nx, T0); field = [T.copy()]
    for i in range(1, len(times_s)):
        dt = times_s[i] - times_s[i - 1]; Tg = gas_T[i]; r = alpha * dt / dx ** 2
        a = np.full(nx, -r); b = np.full(nx, 1 + 2 * r); c = np.full(nx, -r); d = T.copy()
        Ts = T[0]
        hr = eps * SIGMA * ((Tg + 273.15) ** 2 + (Ts + 273.15) ** 2) * ((Tg + 273.15) + (Ts + 273.15))
        hh = h_c + hr
        b[0] = 1 + 2 * r + 2 * r * hh * dx / k; c[0] = -2 * r
        d[0] = T[0] + 2 * r * hh * dx / k * Tg
        a[-1] = -2 * r; b[-1] = 1 + 2 * r
        for j in range(1, nx):
            w = a[j] / b[j - 1]; b[j] -= w * c[j - 1]; d[j] -= w * d[j - 1]
        T = T.copy(); T[-1] = d[-1] / b[-1]
        for j in range(nx - 2, -1, -1):
            T[j] = (d[j] - c[j] * T[j + 1]) / b[j]
        T = np.clip(T, T0, 1300.0); field.append(T.copy())
    return np.array(field)            # (ntime, nx)


def iso834(t_s):
    """ISO-834 standard fire gas temperature (deg C)."""
    return 20.0 + 345.0 * np.log10(8.0 * (t_s / 60.0) + 1.0)


def demo():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    t = np.linspace(0, 5400, 271)        # 90 min
    Tg = iso834(t)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    ax[0].plot(t / 60, Tg, "r-", lw=2, label="gas (ISO-834)")
    for cov, c in [(0.025, "#1565C0"), (0.04, "#2E7D32"), (0.06, "#7B1FA2")]:
        Tr = rebar_temperature(Tg, t, cover=cov)
        ax[0].plot(t / 60, Tr, "--", color=c, lw=1.8, label=f"rebar @ {cov*1000:.0f}mm cover")
    ax[0].set_xlabel("time (min)"); ax[0].set_ylabel("temperature (°C)")
    ax[0].set_title("ISO-834: rebar lags & peaks below gas\n(1-D conduction through cover)")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    # compare to the empirical 'gas x2.23 applied directly'
    t2 = np.linspace(0, 1800, 121)
    raw = 20 + (300 - 20) * np.clip(np.minimum(t2 / 300, (1500 - t2) / 1000), 0, 1)  # toy CFAST-ish
    Tg2 = 20 + (raw - 20) * 2.23          # FDS-calibrated gas
    Treb = rebar_temperature(Tg2, t2, cover=0.04)
    ax[1].plot(t2 / 60, raw, ":", color="gray", lw=1.6, label="CFAST raw gas")
    ax[1].plot(t2 / 60, Tg2, "r-", lw=2, label="gas ×2.23 (applied directly = old)")
    ax[1].plot(t2 / 60, Treb, "g--", lw=2, label="rebar via 1-D conduction (new)")
    ax[1].set_xlabel("time (min)"); ax[1].set_ylabel("temperature (°C)")
    ax[1].set_title(f"Old vs new: peak gas {Tg2.max():.0f}°C → rebar {Treb.max():.0f}°C\n"
                    "physics replaces the direct-gas shortcut")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    fig.suptitle("1-D RC-section heat transfer (FTMI-lite) — gas temperature → rebar temperature",
                 fontweight="bold")
    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / "figures" / "fire_heat_conduction.png"
    fig.savefig(out, dpi=130, bbox_inches="tight"); print(f"saved {out}")
    print(f"ISO-834 90min: gas peak {Tg.max():.0f}°C, rebar@40mm peak "
          f"{rebar_temperature(Tg, t, cover=0.04).max():.0f}°C")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--demo", action="store_true")
    ap.parse_args(); demo()
