"""Nonlinear 6-DOF equations of motion, manuscript Section 2 (full equations in the author's previous work [54]).

State x = [xE, yE, zE, u, v, w, phi, theta, psi, p, q, r] (NED, zE positive down).
Control (after actuators) d = [de, da, dr, dT]."""
import numpy as np
from numba import njit
from . import params as prm

G = prm.G
RHO = prm.RHO


@njit(cache=True)
def rot_b2e(phi, th, psi):
    cph, sph = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(th), np.sin(th)
    cps, sps = np.cos(psi), np.sin(psi)
    R = np.empty((3, 3))
    R[0, 0] = cth * cps; R[0, 1] = sph * sth * cps - cph * sps; R[0, 2] = cph * sth * cps + sph * sps
    R[1, 0] = cth * sps; R[1, 1] = sph * sth * sps + cph * cps; R[1, 2] = cph * sth * sps - sph * cps
    R[2, 0] = -sth;      R[2, 1] = sph * cth;                   R[2, 2] = cph * cth
    return R


@njit(cache=True)
def air_data(x, wind_ned):
    R = rot_b2e(x[6], x[7], x[8])
    wb = R.T @ wind_ned
    ua = x[3] - wb[0]; va = x[4] - wb[1]; wa = x[5] - wb[2]
    Va = np.sqrt(ua * ua + va * va + wa * wa)
    if Va < 1e-3:
        Va = 1e-3
    alpha = np.arctan2(wa, ua)
    beta = np.arcsin(min(1.0, max(-1.0, va / Va)))
    return Va, alpha, beta


@njit(cache=True)
def deriv(x, d, wind_ned, P):
    m = P[0]; Ix = P[1]; Iy = P[2]; Iz = P[3]; Ixz = P[4]
    S = P[5]; b = P[6]; c = P[7]; Tmax = P[8]; dxcg = P[9]
    u, v, w = x[3], x[4], x[5]
    phi, th, psi = x[6], x[7], x[8]
    p, q, r = x[9], x[10], x[11]
    de, da, dr, dT = d[0], d[1], d[2], d[3]

    Va, alpha, beta = air_data(x, wind_ned)
    qd = 0.5 * RHO * Va * Va
    ph = p * b / (2 * Va); qh = q * c / (2 * Va); rh = r * b / (2 * Va)

    CL = P[10] + P[11] * alpha + P[12] * qh + P[13] * de
    CD = P[14] + P[15] * alpha + P[16] * alpha * alpha + P[17] * de
    Cm = P[18] + P[19] * alpha + P[20] * qh + P[21] * de + CL * dxcg / c
    CY = P[22] * beta + P[23] * ph + P[24] * rh + P[25] * da + P[26] * dr
    Cl = P[27] * beta + P[28] * ph + P[29] * rh + P[30] * da + P[31] * dr
    Cn = P[32] * beta + P[33] * ph + P[34] * rh + P[35] * da + P[36] * dr

    ca, sa = np.cos(alpha), np.sin(alpha)
    Fx = qd * S * (-CD * ca + CL * sa) + Tmax * dT - m * G * np.sin(th)
    Fy = qd * S * CY + m * G * np.sin(phi) * np.cos(th)
    Fz = qd * S * (-CD * sa - CL * ca) + m * G * np.cos(phi) * np.cos(th)
    L = qd * S * b * Cl; M = qd * S * c * Cm; N = qd * S * b * Cn

    xd = np.empty(12)
    R = rot_b2e(phi, th, psi)
    vb = np.array([u, v, w])
    xd[0:3] = R @ vb
    xd[3] = Fx / m - (q * w - r * v)
    xd[4] = Fy / m - (r * u - p * w)
    xd[5] = Fz / m - (p * v - q * u)
    tth = np.tan(th); cth = np.cos(th)
    xd[6] = p + np.sin(phi) * tth * q + np.cos(phi) * tth * r
    xd[7] = np.cos(phi) * q - np.sin(phi) * r
    xd[8] = (np.sin(phi) * q + np.cos(phi) * r) / cth
    # Euler's rigid-body equation: I w_dot = M - w x (I w)
    l1 = L + (Iy - Iz) * q * r + Ixz * p * q
    m1 = M + (Iz - Ix) * p * r + Ixz * (r * r - p * p)
    n1 = N + (Ix - Iy) * p * q - Ixz * q * r
    det = Ix * Iz - Ixz * Ixz
    xd[9] = (Iz * l1 + Ixz * n1) / det
    xd[10] = m1 / Iy
    xd[11] = (Ixz * l1 + Ix * n1) / det
    return xd


@njit(cache=True)
def rk4(x, d, wind_ned, P, dt):
    k1 = deriv(x, d, wind_ned, P)
    k2 = deriv(x + 0.5 * dt * k1, d, wind_ned, P)
    k3 = deriv(x + 0.5 * dt * k2, d, wind_ned, P)
    k4 = deriv(x + dt * k3, d, wind_ned, P)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


@njit(cache=True)
def actuator_step(act, cmd, dt, tau, rate_max, defl_max):
    """First-order lag with rate and position limits (Section 2.10), surfaces only."""
    out = act.copy()
    for i in range(3):
        c = min(defl_max, max(-defl_max, cmd[i]))
        rate = (c - act[i]) / tau
        rate = min(rate_max, max(-rate_max, rate))
        out[i] = min(defl_max, max(-defl_max, act[i] + rate * dt))
    return out


def trim(V=prm.V_CRUISE, gamma=0.0, P=None, alt=100.0):
    """Wings-level trim at airspeed V and flight-path angle gamma. Returns state x0 and controls d0."""
    from scipy.optimize import fsolve
    P = prm.nominal_vector() if P is None else P

    def res(z):
        a, de, dT = z
        x = np.zeros(12)
        x[2] = -alt
        x[3] = V * np.cos(a); x[5] = V * np.sin(a)
        x[7] = a + gamma
        xd = deriv(x, np.array([de, 0.0, 0.0, dT]), np.zeros(3), P)
        return [xd[3], xd[5], xd[10]]
    a, de, dT = fsolve(res, [0.04, -0.01, 0.4], xtol=1e-12)
    x = np.zeros(12); x[2] = -alt
    x[3] = V * np.cos(a); x[5] = V * np.sin(a); x[7] = a + gamma
    return x, np.array([de, 0.0, 0.0, dT])
