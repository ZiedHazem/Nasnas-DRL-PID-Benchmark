"""Reproduce manuscript Section 2.11: trim, linear modes, and an open-loop doublet response."""
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from nasnas import dynamics as dy, params as prm

x0, d0 = dy.trim()
print('Trim: alpha = %.2f deg, de = %.2f deg, dT = %.3f' % (np.degrees(x0[7]), np.degrees(d0[0]), d0[3]))
P = prm.nominal_vector(); w = np.zeros(3)
f = lambda z: dy.deriv(np.concatenate([x0[:3], z]), d0, w, P)[3:]
z0 = x0[3:]; A = np.zeros((9, 9)); h = 1e-6
for i in range(9):
    e = np.zeros(9); e[i] = h; A[:, i] = (f(z0 + e) - f(z0 - e)) / (2 * h)
for l in sorted(np.linalg.eigvals(A), key=abs):
    if l.imag < -1e-9 or abs(l) < 1e-9: continue
    if abs(l.imag) < 1e-9: print('  real mode: time constant %.3f s' % (-1 / l.real))
    else: print('  oscillatory: wn = %.3f rad/s, zeta = %.3f, period = %.2f s' % (abs(l), -l.real / abs(l), 2 * np.pi / l.imag))
dt = 0.01; T = 40.0; x = x0.copy(); act = d0[:3].copy(); X = []
for k in range(int(T / dt)):
    t = k * dt; c = d0.copy()
    for t0, i in ((2, 0), (12, 1), (24, 2)):
        if t0 <= t < t0 + 0.5: c[i] += np.deg2rad(3)
        elif t0 + 0.5 <= t < t0 + 1.0: c[i] -= np.deg2rad(3)
    act = dy.actuator_step(act, c[:3], dt, prm.TAU_ACT, prm.RATE_MAX, prm.DEFL_MAX)
    x = dy.rk4(x, np.array([*act, c[3]]), w, P, dt); X.append(x.copy())
X = np.array(X); t = np.arange(len(X)) * dt
fig, ax = plt.subplots(1, 3, figsize=(9, 2.6))
ax[0].plot(t, -X[:, 2]); ax[0].set_ylabel('Altitude (m)')
ax[1].plot(t, np.degrees(X[:, 6:9] - x0[6:9])); ax[1].set_ylabel('Euler angles (deg)'); ax[1].legend(['phi', 'theta', 'psi'])
ax[2].plot(t, X[:, 9:12]); ax[2].set_ylabel('Rates (rad/s)'); ax[2].legend(['p', 'q', 'r'])
for a in ax: a.set_xlabel('Time (s)'); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig('openloop_check.png', dpi=200)
print('max bank after aileron doublet: %.1f deg' % np.degrees(np.abs(X[1200:2400, 6]).max()))
