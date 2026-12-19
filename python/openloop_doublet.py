"""Open-loop doublet response of the 6-DOF model from trimmed level flight (data for Figure 2).

Doublets (1 s per half-cycle, about the trim deflections; throttle held at trim):
  elevator +-3 deg at t = 2-4 s, aileron +-2 deg at t = 12-14 s, rudder +-2 deg at t = 24-26 s.
The city blocks in panel (i) are generic, illustrative boxes (fixed random seed).

Usage: python openloop_doublet.py --out ../matlab/data/openloop.mat
"""
import argparse
import os

import numpy as np
from scipy.io import savemat

from nasnas import dynamics as dy, params as prm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='../matlab/data/openloop.mat')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)

    x0, d0 = dy.trim()
    P = prm.nominal_vector()
    w = np.zeros(3)
    dt, T = 0.01, 40.0
    x = x0.copy()
    act = d0[:3].copy()
    D = [(2, 0, 3.0), (12, 1, 2.0), (24, 2, 2.0)]   # (start time, channel, amplitude in deg)
    X = [x.copy()]
    U = [np.array([*act, d0[3]])]
    for k in range(int(T / dt)):
        t = k * dt
        c = d0.copy()
        for t0, i, amp in D:
            if t0 <= t < t0 + 1:
                c[i] += np.deg2rad(amp)
            elif t0 + 1 <= t < t0 + 2:
                c[i] -= np.deg2rad(amp)
        act = dy.actuator_step(act, c[:3], dt, prm.TAU_ACT, prm.RATE_MAX, prm.DEFL_MAX)
        x = dy.rk4(x, np.array([*act, c[3]]), w, P, dt)
        X.append(x.copy())
        U.append(np.array([*act, c[3]]))
    X, U = np.array(X), np.array(U)
    t = np.arange(len(X)) * dt
    AD = np.array([dy.air_data(xx, w) for xx in X])

    print('trim alpha %.2f deg, elevator %.2f deg, throttle %.3f' % (np.degrees(x0[7]), np.degrees(d0[0]), d0[3]))
    print('altitude %.1f-%.1f m, airspeed %.2f-%.2f m/s, max bank %.1f deg, end north %.0f m, east %.0f m' % (
        (-X[:, 2]).min(), (-X[:, 2]).max(), AD[:, 0].min(), AD[:, 0].max(),
        np.degrees(np.abs(X[:, 6])).max(), X[-1, 0], X[-1, 1]))

    rng = np.random.default_rng(7)
    n = 45
    B = np.column_stack([rng.uniform(60, 1450, n), rng.uniform(-130, 170, n), rng.uniform(20, 45, n),
                         rng.uniform(20, 45, n), rng.uniform(15, 70, n)])
    savemat(a.out, dict(t=t, north=X[:, 0], east=X[:, 1], alt=-X[:, 2], u=X[:, 3], v=X[:, 4], w=X[:, 5],
                        phi=np.degrees(X[:, 6]), theta=np.degrees(X[:, 7]), psi=np.degrees(X[:, 8]),
                        p=np.degrees(X[:, 9]), q=np.degrees(X[:, 10]), r=np.degrees(X[:, 11]),
                        de=np.degrees(U[:, 0]), da=np.degrees(U[:, 1]), dr=np.degrees(U[:, 2]), dT=100 * U[:, 3],
                        Va=AD[:, 0], alpha=np.degrees(AD[:, 1]), beta=np.degrees(AD[:, 2]),
                        Vcr=float(prm.V_CRUISE), doublets=np.array([[2, 4], [12, 14], [24, 26]], float), buildings=B))
    print('written:', a.out)


if __name__ == '__main__':
    main()
