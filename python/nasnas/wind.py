"""Wind model: steady wind + discrete (1-cosine) gust pulses + Dryden turbulence (Section 2.8, Table 13)."""
import numpy as np
from . import params as prm


class Wind:
    def __init__(self, rng, enabled, dt):
        self.rng, self.enabled, self.dt = rng, enabled, dt
        self.xu = 0.0; self.xv = np.zeros(2); self.xw = np.zeros(2)
        self.gusts = []      # (t0, dur, amp_vector)
        self.t = 0.0

    def _maybe_new_gust(self):
        if self.rng.random() < prm.GUST_RATE * self.dt:
            amp = self.rng.uniform(*prm.GUST_AMP); dur = self.rng.uniform(*prm.GUST_DUR)
            hd = self.rng.uniform(0, 2 * np.pi)
            v = np.array([np.cos(hd), np.sin(hd), prm.GUST_VERTICAL_FRACTION * self.rng.choice([-1, 1])])
            self.gusts.append((self.t, dur, amp * v / np.linalg.norm(v)))

    def _dryden_body(self, Va):
        """Beard & McLain Dryden forming filters, Euler-discretised, body axes."""
        su, sv, sw = prm.DRYDEN_SIGMA; Lu, Lv, Lw = prm.DRYDEN_L; dt = self.dt
        n = self.rng.standard_normal(3) / np.sqrt(dt)
        a = Va / Lu
        self.xu += dt * (-a * self.xu + su * np.sqrt(2 * a) * n[0])
        out = [self.xu]
        for st, s, L, k in ((self.xv, sv, Lv, 1), (self.xw, sw, Lw, 2)):
            b = Va / L
            # H(s) = s*sqrt(3b) (s + b/sqrt3)/(s+b)^2 in controllable canonical form
            x1, x2 = st
            x1d = x2; x2d = -b * b * x1 - 2 * b * x2 + n[k]
            st[0] += dt * x1d; st[1] += dt * x2d
            out.append(s * np.sqrt(3 * b) * (b / np.sqrt(3) * st[0] + st[1]))
        return np.array(out)

    def ned(self, R_b2e, Va):
        """Inertial wind vector for the current step; call once per step."""
        if not self.enabled:
            self.t += self.dt; return np.zeros(3)
        self._maybe_new_gust()
        g = np.zeros(3)
        keep = []
        for t0, dur, amp in self.gusts:
            tau = self.t - t0
            if tau <= dur:
                g += amp * 0.5 * (1 - np.cos(2 * np.pi * tau / dur)); keep.append((t0, dur, amp))
        self.gusts = keep
        turb = R_b2e @ self._dryden_body(max(Va, 5.0))
        self.t += self.dt
        return prm.STEADY_WIND_NED + g + turb
