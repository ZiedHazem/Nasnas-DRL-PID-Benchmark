"""Flyable reference trajectories (manuscript Section 4.5, Table 10 durations).

Every reference is built from straight, constant-radius and variable-radius segments flown at
the cruise airspeed, so curvature never requires more than ~35 deg of bank (minimum radius 200 m)."""
import numpy as np
from .params import G, V_CRUISE

DT = 0.01
ALPHA_TRIM = np.deg2rad(2.32)


class Reference:
    def __init__(self, name, t, pos, psi, psidot, gamma, V, events):
        self.name = name
        self.t, self.pos, self.psi, self.psidot, self.gamma, self.V = t, pos, psi, psidot, gamma, V
        self.phi = np.arctan(V * psidot / G)                      # coordinated-turn bank
        self.theta = gamma + ALPHA_TRIM / np.cos(self.phi)        # pitch feed-forward
        self.events = events                                      # list of (t_onset, commanded heading change [rad], t_end)
        self.turning = np.abs(psidot) > 1e-3
        self.climbing = np.abs(gamma) > 1e-3
        self.n = len(t)

    @property
    def duration(self):
        return self.t[-1]


def _build(name, segs, V=V_CRUISE, alt0=100.0, psi0=0.0, dt=DT):
    """segs: list of (duration, psidot_fn(tau) or const, climb_rate). Returns Reference."""
    psid, climb = [], []
    events = []
    tcur = 0.0
    for dur, rate, vz in segs:
        n = int(round(dur / dt))
        tau = np.arange(n) * dt
        r = rate(tau) if callable(rate) else np.full(n, rate)
        if np.any(np.abs(r) > 1e-3):
            events.append((tcur, float(np.sum(r) * dt), tcur + dur))
        psid.append(r); climb.append(np.full(n, vz)); tcur += n * dt
    psid = np.concatenate(psid); climb = np.concatenate(climb)
    n = len(psid)
    t = np.arange(n) * dt
    gamma = np.arcsin(climb / V)
    psi = psi0 + np.concatenate([[0.0], np.cumsum(psid[:-1] * dt)])
    vh = V * np.cos(gamma)
    pos = np.zeros((n, 3))
    pos[1:, 0] = np.cumsum(vh[:-1] * np.cos(psi[:-1]) * dt)
    pos[1:, 1] = np.cumsum(vh[:-1] * np.sin(psi[:-1]) * dt)
    pos[:, 2] = -alt0 - np.concatenate([[0.0], np.cumsum(climb[:-1] * dt)])   # NED down
    return Reference(name, t, pos, psi, psid, gamma, np.full(n, V), events)


def straight_heading_change(V=V_CRUISE):
    R = 200.0; dpsi = np.deg2rad(30.0); w = V / R; tt = dpsi / w           # 2.9 s turn
    return _build('straight', [(10.0, 0.0, 0.0), (tt, w, 0.0), (30.0 - 10.0 - tt, 0.0, 0.0)], V)


def lawnmower(V=V_CRUISE):
    R = 200.0; L = 600.0; w = V / R; tt = np.pi / w; ts = L / V
    return _build('lawnmower', [(ts, 0.0, 0.0), (tt, w, 0.0), (ts, 0.0, 0.0), (tt, -w, 0.0), (ts, 0.0, 0.0)], V)


def spiral(V=V_CRUISE):
    lead = 3.0; T = 92.0 - lead; R0, R1 = 200.0, 500.0
    rate = lambda tau: V / (R0 + (R1 - R0) * tau / T)                 # radius grows linearly in time
    return _build('spiral', [(lead, 0.0, 0.0), (T, rate, 0.0)], V)


def figure_eight(V=V_CRUISE):
    lead = 2.0; R = 245.0; w = V / R; tt = 2 * np.pi / w
    return _build('figure8', [(lead, 0.0, 0.0), (tt, w, 0.0), (tt, -w, 0.0)], V)


def helical_climb(V=V_CRUISE, vz=1.5):
    lead = 2.0; R = 250.0; T = 52.0 - lead
    w = V * np.cos(np.arcsin(vz / V)) / R
    return _build('helix', [(lead, 0.0, 0.0), (T, w, vz)], V)


EVAL_TRAJECTORIES = {'straight': straight_heading_change, 'lawnmower': lawnmower,
                     'spiral': spiral, 'figure8': figure_eight, 'helix': helical_climb}
PRETTY = {'straight': 'Straight line with heading change', 'lawnmower': 'Lawnmower survey',
          'spiral': 'Spiral search', 'figure8': 'Figure-eight', 'helix': 'Helical climb'}


def level_flight(T=20.0, V=V_CRUISE):
    """Curriculum Stage 1: straight and level flight."""
    return _build('level', [(T, 0.0, 0.0)], V)


def random_simple(rng, V=V_CRUISE):
    """Curriculum Stage 2: one gentle turn (30-180 deg, R 300-500 m) and optional mild climb."""
    R = rng.uniform(300.0, 500.0); ang = np.deg2rad(rng.uniform(30.0, 180.0)) * rng.choice([-1, 1])
    w = np.sign(ang) * V / R; tt = abs(ang) / abs(w)
    vz = rng.choice([0.0, 0.0, rng.uniform(-1.0, 1.0)])
    lead = rng.uniform(3.0, 8.0)
    return _build('simple', [(lead, 0.0, 0.0), (tt, w, vz), (max(5.0, 40.0 - lead - tt), 0.0, 0.0)], V)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
