"""Aircraft, actuator and disturbance parameters (manuscript Tables 1, 2 and Section 2)."""
import numpy as np

G = 9.81
RHO = 1.225
V_CRUISE = 36.11

# --- index map of the parameter vector used by the numba dynamics -----------------
NAMES = ['m', 'Ix', 'Iy', 'Iz', 'Ixz', 'S', 'b', 'c', 'Tmax', 'dxcg',
         'CL0', 'CLa', 'CLq', 'CLde',
         'CD0', 'CDa', 'CDa2', 'CDde',
         'Cm0', 'Cma', 'Cmq', 'Cmde',
         'CYb', 'CYp', 'CYr', 'CYda', 'CYdr',
         'Clb', 'Clp', 'Clr', 'Clda', 'Cldr',
         'Cnb', 'Cnp', 'Cnr', 'Cnda', 'Cndr']
IDX = {n: i for i, n in enumerate(NAMES)}

NOMINAL = dict(
    m=75.0, Ix=18.60, Iy=15.20, Iz=31.80, Ixz=1.05, S=2.05, b=3.80, c=0.539, Tmax=175.0, dxcg=0.0,
    CL0=0.25, CLa=5.0, CLq=3.5, CLde=0.40,
    CD0=0.035, CDa=0.12, CDa2=0.85, CDde=0.02,
    Cm0=0.02, Cma=-0.85, Cmq=-12.0, Cmde=-1.20,
    CYb=-0.60, CYp=-0.10, CYr=0.15, CYda=0.0, CYdr=0.20,
    Clb=-0.08, Clp=-0.30, Clr=0.05, Clda=0.35, Cldr=0.02,
    Cnb=0.10, Cnp=-0.02, Cnr=-0.12, Cnda=-0.02, Cndr=-0.10)


def nominal_vector():
    return np.array([NOMINAL[n] for n in NAMES], dtype=np.float64)


AERO = NAMES[10:]          # aerodynamic coefficients perturbed by +-10 %
INERTIA = ['Ix', 'Iy', 'Iz', 'Ixz']


def perturbed_vector(rng, aero_frac=0.10, inertia_frac=0.10, mass_frac=0.05, cg_frac=0.05):
    """Section 4.6: +-10 % aerodynamic and inertia parameters, +-5 % mass and CG location.
    Each parameter is drawn independently and uniformly; CG shift is a fraction of the chord."""
    P = nominal_vector()
    for n in AERO:
        P[IDX[n]] *= 1.0 + rng.uniform(-aero_frac, aero_frac)
    for n in INERTIA:
        P[IDX[n]] *= 1.0 + rng.uniform(-inertia_frac, inertia_frac)
    P[IDX['m']] *= 1.0 + rng.uniform(-mass_frac, mass_frac)
    P[IDX['dxcg']] = rng.uniform(-cg_frac, cg_frac) * NOMINAL['c']
    return P


# --- actuators (Section 2.10) ----------------------------------------------------
TAU_ACT = 0.05          # s, elevator / aileron / rudder
DEFL_MAX = 0.35         # rad
RATE_MAX = 1.0          # rad/s

# --- wind (Sections 2.8, 4.6) ------------------------------------------------------
STEADY_WIND_NED = np.array([5.0, 3.0, 2.0])   # m/s, inertial frame
DRYDEN_SIGMA = np.array([1.5, 1.0, 0.5])      # m/s
DRYDEN_L = np.array([100.0, 80.0, 50.0])      # m
GUST_AMP = (5.0, 10.0)                        # m/s, discrete gust pulses
GUST_DUR = (0.5, 2.0)                         # s
GUST_RATE = 1.0 / 15.0                        # mean number of gust pulses per second (assumption, report it)
GUST_VERTICAL_FRACTION = 0.2                  # vertical share of a gust direction (assumption, report it)

# --- flight envelope / termination (Section 4.4.3) and safety thresholds (Table 8) ---
ALT_MIN, ALT_MAX = 50.0, 200.0                # m (Section 4.4.3)
V_MIN, V_MAX = 15.0, 60.0
PHI_TERM, THETA_TERM = np.deg2rad(90.0), np.deg2rad(60.0)
ALPHA_STALL, BETA_MAX = np.deg2rad(15.0), np.deg2rad(20.0)
PHI_MAX, THETA_MAX = np.deg2rad(60.0), np.deg2rad(45.0)
