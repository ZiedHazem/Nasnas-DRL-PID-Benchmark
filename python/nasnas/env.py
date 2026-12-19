"""Trajectory-tracking environment (manuscript Section 4).

Single-agent observation (24-D, Section 4.3): 12 aircraft states, 6 reference signals
[xr, yr, zr, psi_r, V_r, gamma_r] and 6 tracking errors [along, cross, vertical, phi_e, theta_e, psi_e].
MATD3 local observations (Eqs. 58-59): o_L (8-D) and o_D (10-D), see `local_obs`.
Reward: Eqs. (66)-(72) with Table 8 weights; MATD3 agent rewards Eq. (65)."""
import numpy as np
from . import params as prm
from . import dynamics as dy
from . import trajectories as tj
from .wind import Wind

W = dict(X=1.0, Y=1.0, Z=1.5, phi=0.5, theta=0.5, psi=0.5, u=0.1, v=0.1, w=0.1,
         de=0.01, da=0.01, dr=0.01, dT=0.01)
SIGMA_R = 10.0          # narrow scale (manuscript Eq. 72): precision near the reference
SIGMA_R2 = 1000.0       # wide scale: keeps a learning signal up to ~50 m tracking error


def norm_reward(r):
    """Two-scale exponential normalisation, in (0, 1]."""
    return 0.5 * (np.exp(r / SIGMA_R) + np.exp(r / SIGMA_R2))
LAMBDA_G, LAMBDA_I = 0.7, 0.3
CONDITIONS = ('nominal', 'parametric', 'wind')
OBS_DIM, ACT_DIM = 24, 4
OBS_L, OBS_D = 8, 10
MAX_TRACK_ERR = 150.0   # m, additional termination (not in the original manuscript; report it)


# Attitude-command mode: the agent outputs [theta_c, phi_c, beta_c, dT]; a fixed inner stability-augmentation
# loop (same structure and gains as the PID baseline's inner loops) converts them to surface deflections at 100 Hz.
THETA_RANGE = np.deg2rad(15.0)    # theta_c = theta_trim + 15 deg * a0
PHI_RANGE = np.deg2rad(45.0)      # phi_c = 45 deg * a1
BETA_RANGE = np.deg2rad(5.0)      # beta_c = 5 deg * a2
INNER = dict(k_phi=1.2, k_p=0.22, k_th=1.6, k_q=0.25, k_r=0.25, k_beta=0.4)


class NasnasEnv:
    def __init__(self, seed=0, dt=0.01, control='attitude'):
        self.rng = np.random.default_rng(seed)
        self.dt = dt
        self.control = control          # 'attitude' (agent -> attitude commands) or 'surface' (direct deflections)
        self.x_trim, self.d_trim = dy.trim()

    # ------------------------------------------------------------------ reset
    def reset(self, ref=None, condition='nominal', P=None, rng=None):
        rng = self.rng if rng is None else rng
        self.ref = ref if ref is not None else tj.level_flight()
        self.condition = condition
        if P is not None:
            self.P = P
        elif condition == 'parametric':
            self.P = prm.perturbed_vector(rng)
        else:
            self.P = prm.nominal_vector()
        self.wind = Wind(rng, condition == 'wind', self.dt)
        x = self.x_trim.copy()
        x[0:3] = self.ref.pos[0]
        x[8] = self.ref.psi[0]
        self.x = x
        self.act = self.d_trim[:3].copy()
        self.dT = self.d_trim[3]
        self.k = 0
        self.wind_ned = np.zeros(3)
        return self._obs()

    # ------------------------------------------------------------- helpers
    @staticmethod
    def action_to_cmd(a):
        a = np.clip(a, -1, 1)
        return np.array([prm.DEFL_MAX * a[0], prm.DEFL_MAX * a[1], prm.DEFL_MAX * a[2], 0.5 * (a[3] + 1.0)])

    @staticmethod
    def cmd_to_action(c):
        return np.array([c[0] / prm.DEFL_MAX, c[1] / prm.DEFL_MAX, c[2] / prm.DEFL_MAX, 2 * c[3] - 1.0])

    def errors(self):
        r, k, x = self.ref, self.k, self.x
        dp = x[0:3] - r.pos[k]
        ps = r.psi[k]
        along = np.cos(ps) * dp[0] + np.sin(ps) * dp[1]
        cross = -np.sin(ps) * dp[0] + np.cos(ps) * dp[1]
        vert = -(dp[2])                                       # altitude error (+ above reference)
        Va, alpha, beta = dy.air_data(x, self.wind_ned)
        return dict(along=along, cross=cross, vert=vert,
                    phi=x[6] - r.phi[k], theta=x[7] - r.theta[k], psi=tj.wrap(x[8] - r.psi[k]),
                    Va=Va, alpha=alpha, beta=beta, Verr=Va - r.V[k], pos3d=np.linalg.norm(dp))

    def _obs(self):
        x, r, k = self.x, self.ref, self.k
        e = self.errors(); self._e = e
        s = np.array([x[0] / 1000.0, x[1] / 1000.0, (-x[2] - 100.0) / 100.0,
                      x[3] / prm.V_CRUISE - 1.0, x[4] / 10.0, x[5] / 10.0,
                      x[6], x[7], tj.wrap(x[8]), x[9], x[10], x[11]])
        rf = np.array([r.pos[k, 0] / 1000.0, r.pos[k, 1] / 1000.0, (-r.pos[k, 2] - 100.0) / 100.0,
                       tj.wrap(r.psi[k]), r.V[k] / prm.V_CRUISE - 1.0, r.gamma[k]])
        er = np.array([e['along'] / 10.0, e['cross'] / 10.0, e['vert'] / 10.0, e['phi'], e['theta'], e['psi']])
        return np.concatenate([s, rf, er]).astype(np.float32)

    def local_obs(self):
        """MATD3 local observations. o_L follows Eq. (58). In o_D (Eq. 59) the raw heading psi and
        psi_ref are replaced by the wrapped heading error and the reference turn rate, to avoid the
        +-180 deg discontinuity of raw heading (report this change)."""
        x, r, k, e = self.x, self.ref, self.k, self._e
        oL = np.array([e['vert'] / 10.0, e['Verr'] / 10.0, x[7], x[10], r.theta[k], r.V[k] / prm.V_CRUISE - 1.0,
                       self.act[0] / prm.DEFL_MAX, 2 * self.dT - 1.0], dtype=np.float32)
        oD = np.array([e['cross'] / 10.0, x[6], e['psi'], x[9], x[11], e['beta'], r.phi[k], r.psidot[k],
                       self.act[1] / prm.DEFL_MAX, self.act[2] / prm.DEFL_MAX], dtype=np.float32)
        return oL, oD

    # ---------------------------------------------------------------- step
    def inner_loop(self, a):
        """Stability augmentation: attitude / sideslip commands -> surface commands."""
        a = np.clip(a, -1, 1); x = self.x; g = INNER
        th_c = self.x_trim[7] + THETA_RANGE * a[0]
        phi_c = PHI_RANGE * a[1]
        beta_c = BETA_RANGE * a[2]
        Va, alpha, beta = dy.air_data(x, self.wind_ned)
        de = self.d_trim[0] - g['k_th'] * (th_c - x[7]) + g['k_q'] * x[10]
        da = g['k_phi'] * (phi_c - x[6]) - g['k_p'] * x[9]
        r_c = prm.G * np.tan(x[6]) / max(Va, 10.0) * np.cos(x[7])
        dr = g['k_r'] * (x[11] - r_c) - g['k_beta'] * (beta - beta_c)
        return np.array([de, da, dr, 0.5 * (a[3] + 1.0)])

    def step(self, a):
        cmd = self.inner_loop(a) if self.control == 'attitude' else self.action_to_cmd(a)
        self.last_cmd = cmd
        self.act = dy.actuator_step(self.act, cmd[:3], self.dt, prm.TAU_ACT, prm.RATE_MAX, prm.DEFL_MAX)
        self.dT = cmd[3]
        R = dy.rot_b2e(self.x[6], self.x[7], self.x[8])
        Va_prev = np.linalg.norm(self.x[3:6])
        self.wind_ned = self.wind.ned(R, Va_prev)
        d = np.array([self.act[0], self.act[1], self.act[2], self.dT])
        self.x = dy.rk4(self.x, d, self.wind_ned, self.P, self.dt)
        self.k += 1
        truncated = self.k >= self.ref.n - 1
        obs = self._obs()
        e = self._e
        rew, parts = self.reward(e, d)
        terminated, why = self.check_termination(e)
        info = dict(r_raw=parts['total'], rG=rew, rL=parts['rL'], rD=parts['rD'], why=why)
        return obs, rew, terminated, truncated and not terminated, info

    def reward(self, e, d):
        x = self.x
        r_pos = -(W['X'] * e['along'] ** 2 + W['Y'] * e['cross'] ** 2 + W['Z'] * e['vert'] ** 2)
        r_att = -(W['phi'] * e['phi'] ** 2 + W['theta'] * e['theta'] ** 2 + W['psi'] * e['psi'] ** 2)
        u_ref = self.ref.V[self.k] * np.cos(tj.ALPHA_TRIM)
        r_vel = -(W['u'] * (x[3] - u_ref) ** 2 + W['v'] * x[4] ** 2 + W['w'] * x[5] ** 2)
        r_ctl_L = -(W['de'] * d[0] ** 2 + W['dT'] * d[3] ** 2)
        r_ctl_D = -(W['da'] * d[1] ** 2 + W['dr'] * d[2] ** 2)
        r_safe = 0.0
        if abs(e['alpha']) > prm.ALPHA_STALL or abs(e['beta']) > prm.BETA_MAX:
            r_safe = -100.0
        elif abs(x[6]) > prm.PHI_MAX or abs(x[7]) > prm.THETA_MAX:
            r_safe = -50.0
        total = r_pos + r_att + r_vel + r_ctl_L + r_ctl_D + r_safe          # Eq. (66)
        rG = norm_reward(total)                                              # Eq. (72), two-scale
        # agent-specific terms (Section 4.2): L = altitude, airspeed, pitch; D = lateral, roll, heading, sideslip
        rIL = norm_reward(-(W['Z'] * e['vert'] ** 2 + W['theta'] * e['theta'] ** 2 + W['u'] * (x[3] - u_ref) ** 2
                            + W['w'] * x[5] ** 2) + r_ctl_L + r_safe)
        rID = norm_reward(-(W['Y'] * e['cross'] ** 2 + W['phi'] * e['phi'] ** 2 + W['psi'] * e['psi'] ** 2
                            + W['v'] * x[4] ** 2) + r_ctl_D + r_safe)
        return rG, dict(total=total, rL=LAMBDA_G * rG + LAMBDA_I * rIL, rD=LAMBDA_G * rG + LAMBDA_I * rID)

    def check_termination(self, e):
        x = self.x; h = -x[2]
        if not (prm.ALT_MIN <= h <= prm.ALT_MAX): return True, 'altitude'
        if not (prm.V_MIN <= e['Va'] <= prm.V_MAX): return True, 'airspeed'
        if abs(x[6]) > prm.PHI_TERM: return True, 'roll'
        if abs(x[7]) > prm.THETA_TERM: return True, 'pitch'
        if e['pos3d'] > MAX_TRACK_ERR: return True, 'track'
        if not np.all(np.isfinite(x)): return True, 'nan'
        return False, ''


def curriculum_reference(rng, frac):
    """Stage 1 (first 10 % of episodes): level flight. Stage 2 (10-40 %): simple turns.
    Stage 3 (40-100 %): the five evaluation trajectories with a random disturbance condition."""
    if frac < 0.10:
        return tj.level_flight(), 'nominal', 1
    if frac < 0.40:
        return tj.random_simple(rng), 'nominal', 2
    name = rng.choice(list(tj.EVAL_TRAJECTORIES))
    return tj.EVAL_TRAJECTORIES[name](), rng.choice(CONDITIONS), 3
