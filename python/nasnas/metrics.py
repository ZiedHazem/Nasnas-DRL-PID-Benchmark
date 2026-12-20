"""Evaluation metrics (Table 14 of the paper).

* Heading error is wrapped to [-180, 180] deg before any statistic (avoids +-180 deg wrap spikes).
* Course error (ground-track direction) is also reported: in a crosswind the aircraft must crab,
  so heading error is non-zero even when the ground track is perfect.
* A flight that terminates early is charged the termination threshold (150 m) for the remaining
  samples and is flagged as not completed.
* Settling time: after every curvature change of the reference (turn entry or exit), the time until the
  ground-track (course) error stays within 2 deg, searched until the next change or 15 s; averaged over
  changes. (A '5 % of final value' criterion is not defined for time-varying references.)
* Coupling rejection (Eq. 36): over turning segments, e_total = [e_lon, e_lat] and e_cross = e_lon,
  with e_lon = [altitude error / 5 m, airspeed error / 2 m/s] and e_lat = [cross-track / 5 m,
  heading error / 5 deg]. eta_c = (1 - ||e_cross|| / ||e_total||) * 100 %.
* Control effort: total variation of the normalised commands (surfaces / 0.7 rad, throttle / 1)."""
import numpy as np
from .env import MAX_TRACK_ERR

SCALE = dict(vert=5.0, V=2.0, cross=5.0, psi=np.deg2rad(5.0))


def compute(h, ref):
    """h: dict of time histories from evaluate.rollout; ref: trajectories.Reference."""
    n_full = ref.n - 1
    n = len(h['pos3d'])
    completed = bool(h['completed'])
    pad = n_full - n
    e3 = np.concatenate([h['pos3d'] ** 2, np.full(pad, MAX_TRACK_ERR ** 2)])
    ez = np.concatenate([h['vert'] ** 2, np.full(pad, MAX_TRACK_ERR ** 2)])
    ep = np.concatenate([np.rad2deg(h['psi_err']) ** 2, np.full(pad, 180.0 ** 2)])
    ec = np.concatenate([np.rad2deg(h['course_err']) ** 2, np.full(pad, 180.0 ** 2)])
    m = dict(rmse3d=np.sqrt(e3.mean()), rmse_z=np.sqrt(ez.mean()), rmse_psi=np.sqrt(ep.mean()),
             rmse_course=np.sqrt(ec.mean()), max_dev=float(h['pos3d'].max()) if completed else MAX_TRACK_ERR,
             completed=float(completed))
    # control effort
    u = h['cmd']
    if len(u) > 1:
        rng = np.array([0.7, 0.7, 0.7, 1.0])
        m['control_tv'] = float(np.abs(np.diff(u, axis=0) / rng).sum() / (len(u) / 100.0))   # per second of flight
    else:
        m['control_tv'] = np.nan
    # settling time: after every curvature change of the reference (turn entry or exit), time until the
    # ground-track (course) error stays inside a 2 deg band; window = until next change or 15 s.
    t = h['t']; ce = np.abs(h['course_err']); st = []
    jumps = np.where(np.abs(np.diff(ref.psidot)) > 1e-3)[0] + 1
    jumps = [j for j in jumps if not (j - 1 in jumps)]            # ignore continuous variation (spiral radius)
    band = np.deg2rad(2.0)
    for i, j in enumerate(jumps):
        t0 = ref.t[j]; tlim = min(ref.t[jumps[i + 1]] if i + 1 < len(jumps) else ref.t[-1], t0 + 15.0)
        if t[-1] < tlim:
            st.append(np.nan); continue
        sel = (t >= t0) & (t <= tlim)
        idx = np.where(sel & (ce > band))[0]
        st.append(0.0 if len(idx) == 0 else min(t[idx[-1]] - t0 + 0.01, tlim - t0))
    m['settling'] = float(np.nanmean(st)) if len(st) and not np.all(np.isnan(st)) else np.nan
    # coupling rejection over turning samples
    k = np.arange(n)
    turn = ref.turning[k]
    if turn.sum() > 10:
        elon = np.stack([h['vert'][turn] / SCALE['vert'], h['Verr'][turn] / SCALE['V']], 1)
        elat = np.stack([h['cross'][turn] / SCALE['cross'], h['psi_err'][turn] / SCALE['psi']], 1)
        nl = np.linalg.norm(elon); nt = np.linalg.norm(np.concatenate([elon, elat], 1))
        m['coupling'] = float((1 - nl / nt) * 100) if nt > 0 else np.nan
    else:
        m['coupling'] = np.nan
    return m
