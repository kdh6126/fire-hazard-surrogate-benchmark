# -*- coding: utf-8 -*-
"""FDS 슬라이스(.sf) 바이너리 파서 (FORTRAN unformatted)."""
from __future__ import annotations
import numpy as np
from pathlib import Path


def _rec(f):
    """FORTRAN 레코드 1개 읽기: [int32 len][payload][int32 len]."""
    head = f.read(4)
    if len(head) < 4:
        return None
    n = int(np.frombuffer(head, dtype="<i4")[0])
    payload = f.read(n); f.read(4)
    return payload


def read_slice(path):
    """반환: dict(quantity, units, idx(I1,I2,J1,J2,K1,K2), times(nt), data(nt, ni, nj, nk))."""
    p = Path(path)
    with p.open("rb") as f:
        q = _rec(f).decode("ascii", "ignore").strip()
        sn = _rec(f).decode("ascii", "ignore").strip()
        un = _rec(f).decode("ascii", "ignore").strip()
        idx = np.frombuffer(_rec(f), dtype="<i4")
        I1, I2, J1, J2, K1, K2 = idx[:6]
        ni, nj, nk = I2 - I1 + 1, J2 - J1 + 1, K2 - K1 + 1
        n = ni * nj * nk
        times, data = [], []
        while True:
            tr = _rec(f)
            if tr is None or len(tr) < 4:
                break
            t = float(np.frombuffer(tr, dtype="<f4")[0])
            dr = _rec(f)
            if dr is None or len(dr) < 4 * n:
                break
            arr = np.frombuffer(dr[:4 * n], dtype="<f4").reshape((nk, nj, ni)).transpose(2, 1, 0)
            times.append(t); data.append(arr)
    return {"quantity": q, "short": sn, "units": un, "idx": (int(I1), int(I2), int(J1), int(J2), int(K1), int(K2)),
            "times": np.array(times), "data": np.array(data)}


if __name__ == "__main__":
    import sys
    s = read_slice(sys.argv[1])
    print("quantity:", s["quantity"], "| units:", s["units"])
    print("idx:", s["idx"], "| frames:", len(s["times"]), "| t_end:", s["times"][-1] if len(s["times"]) else None)
    print("data shape:", s["data"].shape, "| min/max:", float(s["data"].min()), float(s["data"].max()))
