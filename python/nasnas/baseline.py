"""Classical cascaded PID baseline.

Outer loops: vector-field lateral guidance -> heading -> bank command; altitude -> pitch command;
along-track error -> airspeed command. Inner loops: roll, pitch, airspeed (throttle), yaw damper.
Uses the same observation information as the agents (reference, errors, aircraft state)."""
import numpy as np
from . import params as prm
from . import trajectories as tj


class CascadedPID:
    def __init__(self, env, gains=None):
        self.env = env
        g = dict(k_cross=1 / 80.0, chi_inf=np.deg2rad(60), k_psi=1.6, phi_max=np.deg2rad(40),
                 k_phi=1.2, k_p=0.22, k_h=0.025, k_hi=0.002, th_max=np.deg2rad(15),
                 k_th=1.6, k_q=0.25, k_along=0.3, dv_max=10.0, k_v=0.06, k_vi=0.02,
                 k_beta=0.4, k_r=0.25)
        if gains: g.update(gains)
        self.g = g
        self.reset()

    def reset(self):
        self.ih = 0.0; self.iv = 0.0

    def act(self):
        env, g = self.env, self.g
        x, r, k, e = env.x, env.ref, env.k, env._e
        dt = env.dt
        # lateral guidance (vector field on cross-track error)
        psi_c = r.psi[k] - g['chi_inf'] * 2 / np.pi * np.arctan(g['k_cross'] * e['cross'])
        from .dynamics import rot_b2e
        vg = rot_b2e(x[6], x[7], x[8]) @ x[3:6]
        chi = np.arctan2(vg[1], vg[0])                      # ground-track course (handles crosswind)
        phi_c = r.phi[k] + g['k_psi'] * tj.wrap(psi_c - chi)
        phi_c = np.clip(phi_c, -g['phi_max'], g['phi_max'])
        da = g['k_phi'] * (phi_c - x[6]) - g['k_p'] * x[9]
        # rudder: yaw damper about the coordinated-turn rate + sideslip feedback
        r_c = prm.G * np.tan(x[6]) / max(e['Va'], 10.0) * np.cos(x[7])
        dr = g['k_r'] * (x[11] - r_c) - g['k_beta'] * e['beta']
        # longitudinal: altitude -> pitch
        self.ih = np.clip(self.ih + (-e['vert']) * dt, -200, 200)
        th_c = r.theta[k] + np.clip(g['k_h'] * (-e['vert']) + g['k_hi'] * self.ih, -g['th_max'], g['th_max'])
        de = env.d_trim[0] - g['k_th'] * (th_c - x[7]) + g['k_q'] * x[10]
        # speed: along-track -> airspeed -> throttle (+ climb and turn feed-forward)
        V_c = r.V[k] + np.clip(-g['k_along'] * e['along'], -g['dv_max'], g['dv_max'])
        ev = V_c - e['Va']
        self.iv = np.clip(self.iv + ev * dt, -20, 20)
        ff = (prm.NOMINAL['m'] * prm.G * np.sin(r.gamma[k])) / prm.NOMINAL['Tmax']
        ff += env.d_trim[3] * (1 / np.cos(r.phi[k]) ** 2 - 1) * 0.6
        dT = np.clip(env.d_trim[3] + ff + g['k_v'] * ev + g['k_vi'] * self.iv, 0, 1)
        return env.cmd_to_action(np.array([de, da, dr, dT]))
