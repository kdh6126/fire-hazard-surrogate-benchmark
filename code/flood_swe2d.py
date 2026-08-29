"""2D shallow-water (Saint-Venant) solver — the same governing equations that
HEC-RAS 2D solves, implemented headless in Python so the whole 1000+ flood
dataset can be generated automatically (no GUI mesh step).

Conservative form, finite-volume, Rusanov (local Lax-Friedrichs) flux:

    dU/dt + dF/dx + dG/dy = S
    U = [h, hu, hv]
    F = [hu, hu^2 + g h^2/2, huv]
    G = [hv, huv, hv^2 + g h^2/2]
    S = bed-slope + Manning friction (friction integrated semi-implicitly)

Wetting/drying is handled with a depth floor; the building footprint is a solid
(reflective) internal obstacle, so the solver resolves the real flow
acceleration / stagnation AROUND the building instead of the old Froude closure
v = Fr*sqrt(g*h).

Validation: `ritter_validation()` runs a 1-D dam break and compares against the
analytical Ritter (1892) solution -> reported L2 error.

  python code/flood_swe2d.py --validate         # Ritter dam-break check
  python code/flood_swe2d.py --building          # demo building-obstacle run
"""

from __future__ import annotations
import argparse, math
from dataclasses import dataclass, field
import numpy as np

_G = 9.81
_HMIN = 1.0e-3          # dry-cell depth threshold (m)


# ----------------------------------------------------------------------------
# Core solver
# ----------------------------------------------------------------------------
@dataclass
class SWEGrid:
    nx: int
    ny: int
    dx: float
    dy: float
    manning: float = 0.03
    g: float = _G
    cfl: float = 0.45
    # state (cell-centred): conserved variables h, hu, hv
    h: np.ndarray = field(default=None)
    hu: np.ndarray = field(default=None)
    hv: np.ndarray = field(default=None)
    bed: np.ndarray = field(default=None)     # bed elevation z(x,y)
    solid: np.ndarray = field(default=None)   # True = building/obstacle cell
    # boundary types per edge: 'wall' | 'open' | 'inflow'
    bc: dict = field(default_factory=lambda: {"W": "open", "E": "open",
                                              "N": "wall", "S": "wall"})
    inflow: dict = field(default_factory=dict)   # {'depth':, 'u':, 'v':}

    def __post_init__(self):
        if self.h is None:
            self.h = np.zeros((self.ny, self.nx))
            self.hu = np.zeros((self.ny, self.nx))
            self.hv = np.zeros((self.ny, self.nx))
        if self.bed is None:
            self.bed = np.zeros((self.ny, self.nx))
        if self.solid is None:
            self.solid = np.zeros((self.ny, self.nx), bool)

    # --- helpers -----------------------------------------------------------
    def velocities(self):
        hsafe = np.maximum(self.h, _HMIN)
        u = np.where(self.h > _HMIN, self.hu / hsafe, 0.0)
        v = np.where(self.h > _HMIN, self.hv / hsafe, 0.0)
        return u, v

    def max_wavespeed(self):
        u, v = self.velocities()
        c = np.sqrt(self.g * np.maximum(self.h, 0.0))
        return float(np.max(np.abs(u) + c)), float(np.max(np.abs(v) + c))


def _flux_x(h, hu, hv, g):
    hsafe = np.maximum(h, _HMIN)
    u = np.where(h > _HMIN, hu / hsafe, 0.0)
    F0 = hu
    F1 = hu * u + 0.5 * g * h * h
    F2 = hu * np.where(h > _HMIN, hv / hsafe, 0.0)
    return F0, F1, F2


def _flux_y(h, hu, hv, g):
    hsafe = np.maximum(h, _HMIN)
    v = np.where(h > _HMIN, hv / hsafe, 0.0)
    G0 = hv
    G1 = hv * np.where(h > _HMIN, hu / hsafe, 0.0)
    G2 = hv * v + 0.5 * g * h * h
    return G0, G1, G2


def _rusanov(hL, huL, hvL, hR, huR, hvR, g, axis):
    """Local Lax-Friedrichs flux across an interface. axis='x' or 'y'."""
    if axis == "x":
        FL = _flux_x(hL, huL, hvL, g); FR = _flux_x(hR, huR, hvR, g)
        cL = np.abs(np.where(hL > _HMIN, huL / np.maximum(hL, _HMIN), 0.0)) + np.sqrt(g * np.maximum(hL, 0))
        cR = np.abs(np.where(hR > _HMIN, huR / np.maximum(hR, _HMIN), 0.0)) + np.sqrt(g * np.maximum(hR, 0))
    else:
        FL = _flux_y(hL, huL, hvL, g); FR = _flux_y(hR, huR, hvR, g)
        cL = np.abs(np.where(hL > _HMIN, hvL / np.maximum(hL, _HMIN), 0.0)) + np.sqrt(g * np.maximum(hL, 0))
        cR = np.abs(np.where(hR > _HMIN, hvR / np.maximum(hR, _HMIN), 0.0)) + np.sqrt(g * np.maximum(hR, 0))
    a = np.maximum(cL, cR)
    UL = (hL, huL, hvL); UR = (hR, huR, hvR)
    return tuple(0.5 * (FL[i] + FR[i]) - 0.5 * a * (UR[i] - UL[i]) for i in range(3))


def _apply_bc_x(g: SWEGrid, h, hu, hv):
    """Build ghost columns at W (left) and E (right). Returns padded arrays."""
    H = np.pad(h, ((0, 0), (1, 1)), mode="edge")
    HU = np.pad(hu, ((0, 0), (1, 1)), mode="edge")
    HV = np.pad(hv, ((0, 0), (1, 1)), mode="edge")
    for side, col in (("W", 0), ("E", -1)):
        t = g.bc[side]
        if t == "wall":
            HU[:, col] = -HU[:, (1 if col == 0 else -2)]
            HV[:, col] = HV[:, (1 if col == 0 else -2)]
            H[:, col] = H[:, (1 if col == 0 else -2)]
        elif t == "inflow":
            d = g.inflow.get("depth", 0.0)
            H[:, col] = d
            HU[:, col] = d * g.inflow.get("u", 0.0)
            HV[:, col] = d * g.inflow.get("v", 0.0)
        # 'open' -> edge padding already transmissive
    return H, HU, HV


def _apply_bc_y(g: SWEGrid, h, hu, hv):
    H = np.pad(h, ((1, 1), (0, 0)), mode="edge")
    HU = np.pad(hu, ((1, 1), (0, 0)), mode="edge")
    HV = np.pad(hv, ((1, 1), (0, 0)), mode="edge")
    for side, row in (("S", 0), ("N", -1)):
        t = g.bc[side]
        if t == "wall":
            HV[row, :] = -HV[(1 if row == 0 else -2), :]
            HU[row, :] = HU[(1 if row == 0 else -2), :]
            H[row, :] = H[(1 if row == 0 else -2), :]
        elif t == "inflow":
            d = g.inflow.get("depth", 0.0)
            H[row, :] = d
            HU[row, :] = d * g.inflow.get("u", 0.0)
            HV[row, :] = d * g.inflow.get("v", 0.0)
    return H, HU, HV


def step(g: SWEGrid, dt: float):
    """Advance one explicit step with Rusanov fluxes + semi-implicit friction."""
    h, hu, hv = g.h, g.hu, g.hv

    # --- x-direction fluxes (vertical interfaces) ---
    H, HU, HV = _apply_bc_x(g, h, hu, hv)
    # interfaces between consecutive cells along x: count nx+1
    hL, hR = H[:, :-1], H[:, 1:]
    huL, huR = HU[:, :-1], HU[:, 1:]
    hvL, hvR = HV[:, :-1], HV[:, 1:]
    Fx = _rusanov(hL, huL, hvL, hR, huR, hvR, g.g, "x")   # shape (ny, nx+1)

    # --- y-direction fluxes (horizontal interfaces) ---
    H, HU, HV = _apply_bc_y(g, h, hu, hv)
    hS, hN = H[:-1, :], H[1:, :]
    huS, huN = HU[:-1, :], HU[1:, :]
    hvS, hvN = HV[:-1, :], HV[1:, :]
    Fy = _rusanov(hS, huS, hvS, hN, huN, hvN, g.g, "y")   # shape (ny+1, nx)

    new = []
    for i in range(3):
        dFx = (Fx[i][:, 1:] - Fx[i][:, :-1]) / g.dx
        dFy = (Fy[i][1:, :] - Fy[i][:-1, :]) / g.dy
        U = (h, hu, hv)[i]
        new.append(U - dt * (dFx + dFy))
    h2, hu2, hv2 = new

    # bed-slope source (well-balanced enough for mild slopes): -g h dz/dx
    if np.any(g.bed):
        dzdx = np.gradient(g.bed, g.dx, axis=1)
        dzdy = np.gradient(g.bed, g.dy, axis=0)
        hu2 -= dt * g.g * h * dzdx
        hv2 -= dt * g.g * h * dzdy

    # depth floor / dry handling
    h2 = np.maximum(h2, 0.0)
    dry = h2 < _HMIN
    hu2 = np.where(dry, 0.0, hu2)
    hv2 = np.where(dry, 0.0, hv2)

    # Manning friction, semi-implicit: d(hu)/dt = -g n^2 |q| hu / h^{7/3}
    if g.manning > 0:
        hsafe = np.maximum(h2, _HMIN)
        speed = np.sqrt(hu2 ** 2 + hv2 ** 2) / hsafe
        cf = g.g * g.manning ** 2 * speed / hsafe ** (4.0 / 3.0)
        fac = 1.0 / (1.0 + dt * cf)
        hu2 *= fac; hv2 *= fac

    # solid (building) cells: reflect -> zero through-flow, keep dry-ish wall
    if g.solid.any():
        h2 = np.where(g.solid, h, h2)        # freeze depth inside obstacle
        hu2 = np.where(g.solid, 0.0, hu2)
        hv2 = np.where(g.solid, 0.0, hv2)

    g.h, g.hu, g.hv = h2, hu2, hv2


def simulate(g: SWEGrid, t_end: float, dt_max: float = 1.0, on_step=None):
    """Run to t_end with adaptive CFL time stepping. Returns final time."""
    t = 0.0
    while t < t_end:
        ax, ay = g.max_wavespeed()
        a = max(ax, ay, 1e-6)
        dt = min(dt_max, g.cfl * min(g.dx, g.dy) / a, t_end - t)
        if dt <= 0:
            break
        step(g, dt)
        t += dt
        if on_step:
            on_step(g, t, dt)
    return t


# ----------------------------------------------------------------------------
# Validation: Ritter (1892) analytical dam break
# ----------------------------------------------------------------------------
def ritter_analytical(x, t, h0, g=_G):
    """Frictionless dam break on a dry bed (dam at x=0, water on x<0)."""
    c0 = math.sqrt(g * h0)
    h = np.empty_like(x, float); u = np.zeros_like(x, float)
    xt = x / t
    left = xt <= -c0
    rare = (xt > -c0) & (xt < 2 * c0)
    right = xt >= 2 * c0
    h[left] = h0; u[left] = 0.0
    h[rare] = (1.0 / (9 * g)) * (2 * c0 - xt[rare]) ** 2
    u[rare] = (2.0 / 3.0) * (c0 + xt[rare])
    h[right] = 0.0; u[right] = 0.0
    return h, u


def ritter_validation(nx=400, L=1000.0, h0=10.0, t_end=20.0, verbose=True):
    """1-D dam break (uniform in y) vs the analytical Ritter solution."""
    dx = 2 * L / nx
    g = SWEGrid(nx=nx, ny=1, dx=dx, dy=dx, manning=0.0, cfl=0.45)
    g.bc = {"W": "open", "E": "open", "N": "wall", "S": "wall"}
    xc = (np.arange(nx) + 0.5) * dx - L
    g.h[0, :] = np.where(xc < 0.0, h0, 0.0)
    simulate(g, t_end, dt_max=0.5)
    u_num, _ = g.velocities()
    h_num = g.h[0, :]; u_num = u_num[0, :]
    h_an, u_an = ritter_analytical(xc, t_end, h0)
    # error over the wetted analytical region
    thr = 0.05
    wet = h_an > thr
    l2_h = math.sqrt(np.mean((h_num[wet] - h_an[wet]) ** 2))
    rel_h = l2_h / h0
    # fair front comparison: same depth threshold on both fields
    front_num = xc[h_num > thr].max() if np.any(h_num > thr) else float("nan")
    front_an = xc[wet].max()
    front_true = 2 * math.sqrt(_G * h0) * t_end       # analytic dry-tip celerity
    if verbose:
        print(f"Ritter dam-break validation (h0={h0} m, t={t_end} s, nx={nx})")
        print(f"  depth  L2 error = {l2_h:.4f} m   ({100*rel_h:.2f}% of h0)")
        print(f"  wave front (h>{thr}m): numeric {front_num:.1f} m  vs  analytic {front_an:.1f} m "
              f"({100*abs(front_num-front_an)/front_an:.2f}% off)  [dry-tip {front_true:.0f} m]")
    return {"l2_depth_m": l2_h, "rel_depth": rel_h,
            "front_num_m": front_num, "front_analytic_m": front_an,
            "xc": xc, "h_num": h_num, "h_an": h_an, "u_num": u_num, "u_an": u_an}


# ----------------------------------------------------------------------------
# Building-obstacle run: real depth + velocity field AROUND the building
# ----------------------------------------------------------------------------
def building_flow(approach_depth_m, approach_velocity_ms, building_w_m, building_d_m,
                  manning=0.03, cell_m=1.0, margin=8.0, t_end=None, riverine=True):
    """Steady-ish flood approaching a rectangular building footprint.

    Inflow on the west edge (depth + velocity); building is a solid obstacle.
    Returns depth & velocity sampled where it matters for structural load:
      - upstream stagnation face (governs hydrodynamic + debris)
      - side (contracted) flow acceleration
    """
    Lx = building_w_m + 2 * margin * building_w_m / max(building_w_m, 1) + 4 * margin
    Lx = 4 * margin + building_w_m + 6 * margin            # upstream + body + long wake
    Ly = building_d_m + 2 * (margin + building_d_m * 0.5)
    nx = max(20, int(Lx / cell_m)); ny = max(15, int(Ly / cell_m))
    g = SWEGrid(nx=nx, ny=ny, dx=cell_m, dy=cell_m, manning=manning, cfl=0.40)
    g.bc = {"W": "inflow", "E": "open", "N": "wall", "S": "wall"}
    g.inflow = {"depth": approach_depth_m, "u": approach_velocity_ms, "v": 0.0}
    # initialise domain with the approach flow so it settles fast
    g.h[:] = approach_depth_m
    g.hu[:] = approach_depth_m * approach_velocity_ms

    # place building: upstream face at x = 4*margin
    x0 = int(4 * margin / cell_m); x1 = x0 + int(building_w_m / cell_m)
    yc = ny // 2; yb = int(building_d_m / cell_m)
    y0 = yc - yb // 2; y1 = y0 + yb
    g.solid[y0:y1, x0:x1] = True

    if t_end is None:
        # a few flow-through times to reach quasi-steady wake
        v = max(approach_velocity_ms, 0.2)
        t_end = 3.5 * Lx / v
    simulate(g, t_end, dt_max=cell_m / max(approach_velocity_ms * 4, 1.0))

    u, v = g.velocities()
    speed = np.sqrt(u ** 2 + v ** 2)
    # upstream stagnation strip (column just west of the building face)
    up_col = max(0, x0 - 1)
    up_depth = float(np.mean(g.h[y0:y1, up_col]))
    up_speed = float(np.mean(speed[y0:y1, up_col]))
    # contracted side flow (rows just outside the building, along its length)
    side_rows = list(range(max(0, y0 - 2), y0)) + list(range(y1, min(ny, y1 + 2)))
    side_band = speed[side_rows, x0:x1] if side_rows else speed[y0:y1, x0:x1]
    side_speed = float(np.max(side_band)) if side_band.size else up_speed
    side_depth = float(np.mean(g.h[side_rows, x0:x1])) if side_rows else up_depth
    return {
        "approach_depth_m": approach_depth_m,
        "approach_velocity_ms": approach_velocity_ms,
        "upstream_depth_m": up_depth,
        "upstream_velocity_ms": up_speed,
        "side_depth_m": side_depth,
        "side_velocity_ms": side_speed,
        "max_velocity_ms": float(np.max(speed)),
        "grid": (nx, ny), "t_end_s": t_end,
        "_field": {"h": g.h, "u": u, "v": v, "solid": g.solid,
                   "x0": x0, "x1": x1, "y0": y0, "y1": y1, "cell_m": cell_m},
    }


# ----------------------------------------------------------------------------
# Validation #2: Stoker (1957) WET-BED dam break -- analytic shock solution.
# This is the standard shock-capturing benchmark that HEC-RAS-class 2D solvers
# are validated against (Ritter only exercises the dry-bed rarefaction; Stoker
# adds a moving hydraulic-jump shock with an exact solution).
# ----------------------------------------------------------------------------
def stoker_analytical(x, t, hL, hR, g=_G):
    cL = math.sqrt(g * hL); cR = math.sqrt(g * hR)

    def u_raref(hm):
        return 2.0 * (cL - math.sqrt(g * hm))

    def u_shock(hm):
        return (hm - hR) * math.sqrt(g * (hm + hR) / (2.0 * hm * hR))

    lo, hi = hR, hL                        # bisection for the star-region depth hm
    for _ in range(100):
        hm = 0.5 * (lo + hi)
        if u_raref(hm) - u_shock(hm) > 0:
            lo = hm
        else:
            hi = hm
    hm = 0.5 * (lo + hi); um = u_raref(hm); cm = math.sqrt(g * hm)
    s = um * hm / (hm - hR)                 # shock speed
    h = np.empty_like(x, float); u = np.zeros_like(x, float)
    xt = x / t
    for i, q in enumerate(xt):
        if q <= -cL:
            h[i] = hL; u[i] = 0.0
        elif q < um - cm:                   # rarefaction fan
            c = (2 * cL - q) / 3.0; u[i] = 2.0 / 3.0 * (q + cL); h[i] = c * c / g
        elif q < s:                         # star region
            h[i] = hm; u[i] = um
        else:
            h[i] = hR; u[i] = 0.0
    return h, u, hm, s


def stoker_validation(nx=600, L=1000.0, hL=10.0, hR=2.0, t_end=20.0, verbose=True):
    dx = 2 * L / nx
    g = SWEGrid(nx=nx, ny=1, dx=dx, dy=dx, manning=0.0, cfl=0.40)
    g.bc = {"W": "open", "E": "open", "N": "wall", "S": "wall"}
    xc = (np.arange(nx) + 0.5) * dx - L
    g.h[0, :] = np.where(xc < 0.0, hL, hR)
    simulate(g, t_end, dt_max=0.5)
    h_num = g.h[0, :]; u_num = g.velocities()[0][0, :]
    h_an, u_an, hm, s = stoker_analytical(xc, t_end, hL, hR)
    l2 = math.sqrt(np.mean((h_num - h_an) ** 2)); rel = l2 / (hL - hR)
    # shock front = rightmost cell still lifted above the downstream level
    lifted = np.where(h_num > hR + 0.5 * (hm - hR))[0]
    shock_num = float(xc[lifted.max()]) if len(lifted) else float("nan")
    shock_an = s * t_end
    if verbose:
        print(f"Stoker wet-bed dam break (hL={hL}, hR={hR}, t={t_end}s, nx={nx})")
        print(f"  star-region depth hm={hm:.3f} m, shock speed s={s:.3f} m/s")
        print(f"  depth L2 error = {l2:.4f} m ({100*rel:.2f}% of (hL-hR))")
        print(f"  shock front: numeric {shock_num:.1f} m vs analytic {shock_an:.1f} m "
              f"({100*abs(shock_num-shock_an)/shock_an:.2f}% off)")
    return {"l2_depth_m": l2, "rel": rel, "hm": hm, "shock_speed": s,
            "shock_num_m": float(shock_num), "shock_analytic_m": shock_an,
            "xc": xc, "h_num": h_num, "h_an": h_an, "u_num": u_num, "u_an": u_an}


def plot_stoker(out_png, nx=600):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = stoker_validation(nx=nx, verbose=False)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(v["xc"], v["h_an"], "k-", lw=2, label="Stoker analytic")
    a1.plot(v["xc"], v["h_num"], "r--", lw=1.6, label=f"2D solver (nx={nx})")
    a1.set_title(f"Wet-bed dam-break DEPTH — shock capture (L2 {100*v['rel']:.2f}%)")
    a1.set_xlabel("x (m)"); a1.set_ylabel("depth (m)"); a1.legend(); a1.grid(alpha=0.3)
    a2.plot(v["xc"], v["u_an"], "k-", lw=2, label="Stoker analytic")
    a2.plot(v["xc"], v["u_num"], "r--", lw=1.6, label="2D solver")
    a2.set_title("Wet-bed dam-break VELOCITY"); a2.set_xlabel("x (m)"); a2.set_ylabel("u (m/s)")
    a2.legend(); a2.grid(alpha=0.3)
    fig.suptitle("2D solver vs Stoker (1957) wet-bed dam break — standard HEC-RAS-class "
                 "shock benchmark", fontweight="bold")
    fig.tight_layout(); fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig); print(f"saved {out_png}")
    return v


# ----------------------------------------------------------------------------
# Pipeline coupling: SWMM approach flow -> 2D near-building depth+velocity series
# ----------------------------------------------------------------------------
def near_building_series(approach_depth, approach_velocity, building_w_m, building_d_m,
                         manning=0.03, riverine=True):
    """Replace the Froude closure with a real 2D field around the building.

    Runs the 2D solver ONCE at the peak approach condition to extract the
    building-induced amplification (windward run-up + corner acceleration),
    which is Froude-similar across the event, then scales the SWMM-derived
    approach time series by those factors. Returns refined depth & velocity
    series plus the peak field (for plotting) and the factors.
    """
    ad = np.asarray(approach_depth, float)
    av = np.asarray(approach_velocity, float)
    if ad.size == 0 or ad.max() <= _HMIN:
        return {"depth": list(ad), "velocity": list(av),
                "runup_factor": 1.0, "vel_factor": 1.0, "field": None,
                "upstream_velocity_ms": 0.0, "max_velocity_ms": 0.0}
    kpk = int(np.argmax(ad))
    dp = float(ad[kpk]); vp = max(float(av[kpk]), 0.15)
    r = building_flow(approach_depth_m=dp, approach_velocity_ms=vp,
                      building_w_m=building_w_m, building_d_m=building_d_m,
                      manning=manning, riverine=riverine)
    runup = r["upstream_depth_m"] / max(dp, _HMIN)              # windward depth run-up
    vfac = r["max_velocity_ms"] / vp                            # corner acceleration
    depth2d = list(ad * runup)
    vel2d = list(np.minimum(av * vfac, 6.0))                    # load-driving velocity
    return {"depth": depth2d, "velocity": vel2d,
            "runup_factor": round(runup, 4), "vel_factor": round(vfac, 4),
            "upstream_velocity_ms": round(r["upstream_velocity_ms"], 4),
            "max_velocity_ms": round(r["max_velocity_ms"], 4),
            "field": r["_field"]}


def plot_ritter(out_png, nx=800, h0=10.0, t_end=20.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = ritter_validation(nx=nx, h0=h0, t_end=t_end, verbose=False)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(v["xc"], v["h_an"], "k-", lw=2, label="Ritter analytic")
    a1.plot(v["xc"], v["h_num"], "r--", lw=1.6, label=f"2D solver (nx={nx})")
    a1.set_title(f"Dam-break depth  (L2 err {100*v['rel_depth']:.2f}% of h0)")
    a1.set_xlabel("x (m)"); a1.set_ylabel("depth (m)"); a1.legend(); a1.grid(alpha=0.3)
    a2.plot(v["xc"], v["u_an"], "k-", lw=2, label="Ritter analytic")
    a2.plot(v["xc"], v["u_num"], "r--", lw=1.6, label="2D solver")
    a2.set_title("Dam-break velocity"); a2.set_xlabel("x (m)"); a2.set_ylabel("u (m/s)")
    a2.legend(); a2.grid(alpha=0.3)
    fig.suptitle("2D shallow-water solver vs Ritter (1892) analytic dam break",
                 fontweight="bold")
    fig.tight_layout(); fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig); print(f"saved {out_png}")
    return v


def plot_building_field(out_png, approach_depth_m=3.0, approach_velocity_ms=2.5,
                        building_w_m=14.0, building_d_m=14.0, manning=0.03):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = building_flow(approach_depth_m, approach_velocity_ms, building_w_m,
                      building_d_m, manning=manning)
    F = r["_field"]; h = F["h"].copy(); u = F["u"]; vv = F["v"]
    spd = np.sqrt(u ** 2 + vv ** 2)
    cm = F["cell_m"]; ny, nx = h.shape
    hm = np.ma.masked_where(F["solid"], h); sm = np.ma.masked_where(F["solid"], spd)
    ext = [0, nx * cm, 0, ny * cm]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    im1 = a1.imshow(hm, origin="lower", extent=ext, cmap="Blues", aspect="equal")
    a1.set_title("water depth (m) — windward run-up"); fig.colorbar(im1, ax=a1, shrink=0.8)
    im2 = a2.imshow(sm, origin="lower", extent=ext, cmap="turbo", aspect="equal")
    st = max(1, nx // 28)
    xs, ys = np.meshgrid(np.arange(nx) * cm, np.arange(ny) * cm)
    a2.quiver(xs[::st, ::st], ys[::st, ::st], u[::st, ::st], vv[::st, ::st],
              color="white", scale=approach_velocity_ms * 30, width=0.003)
    a2.set_title("velocity (m/s) — corner acceleration / wake")
    fig.colorbar(im2, ax=a2, shrink=0.8)
    for a in (a1, a2):
        rx = (F["x0"] * cm, F["y0"] * cm)
        a.add_patch(plt.Rectangle(rx, (F["x1"] - F["x0"]) * cm, (F["y1"] - F["y0"]) * cm,
                    fill=True, color="0.3", ec="k", lw=1.2))
        a.set_xlabel("x (m)"); a.set_ylabel("y (m)")
    fig.suptitle(f"2D flow around building  (approach {approach_depth_m} m, "
                 f"{approach_velocity_ms} m/s)  →  max v = {r['max_velocity_ms']:.2f} m/s, "
                 f"run-up ×{r['upstream_depth_m']/approach_depth_m:.2f}", fontweight="bold")
    fig.tight_layout(); fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig); print(f"saved {out_png}")
    return r


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true", help="Ritter dam-break check")
    ap.add_argument("--building", action="store_true", help="demo building-obstacle run")
    ap.add_argument("--figs", action="store_true", help="write validation + field figures")
    a = ap.parse_args()
    if a.figs:
        from pathlib import Path
        fig = Path(__file__).resolve().parent.parent / "figures"; fig.mkdir(exist_ok=True)
        plot_ritter(fig / "flood_2d_ritter_validation.png")
        plot_building_field(fig / "flood_2d_building_field.png")
        plot_stoker(fig / "flood_2d_stoker_validation.png")
        raise SystemExit
    if a.validate or not (a.validate or a.building):
        for nx in (200, 400, 800):
            ritter_validation(nx=nx, h0=10.0, t_end=20.0)
            print()
    if a.building:
        r = building_flow(approach_depth_m=3.0, approach_velocity_ms=2.0,
                          building_w_m=14.0, building_d_m=14.0)
        print("building-obstacle flow:")
        for k, val in r.items():
            if k != "_field":
                print(f"  {k:24s} {val}")
