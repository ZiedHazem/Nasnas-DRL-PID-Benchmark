"""Export the benchmark results to MATLAB .mat files used by the MATLAB figure scripts (Figures 3-10).

Inputs : results/episodes.csv, results/histories/*.npz, runs/*/eval_log.csv, and the summary
         numbers computed by calc_numbers.py (results/numbers.json).
Outputs: <outdir>/references.mat, traj_<name>.mat (x5), learning.mat, summary.mat

Usage  : python export_matlab_data.py --out ../matlab/data
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.io import savemat

from nasnas import trajectories as tj

ALG = ['DDPG', 'TD3', 'SAC', 'PPO', 'MATD3']


def median_seed(ep, a, t):
    """Seed whose nominal 3D RMSE is closest to the median over the five seeds."""
    x = ep[(ep.algo == a) & (ep.traj == t) & (ep.cond == 'nominal')].groupby('seed')['rmse3d'].mean()
    return int((x - x.median()).abs().idxmin())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--numbers', default='results/numbers.json')
    ap.add_argument('--out', default='../matlab/data')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ep = pd.read_csv(os.path.join(a.results, 'episodes.csv'))
    T = list(tj.EVAL_TRAJECTORIES)

    # Figures 4-8: nominal flight of PID and of the median-RMSE seed of each DRL algorithm
    for t in T:
        D = {}
        for alg in ['PID'] + ALG:
            s = 0 if alg == 'PID' else median_seed(ep, alg, t)
            h = np.load(os.path.join(a.results, 'histories', f'{alg}_s{s}_{t}_nominal.npz'))
            D[alg] = dict(t=h['t'], north=h['pos'][:, 0], east=h['pos'][:, 1], alt=-h['pos'][:, 2],
                          alt_err=h['vert'], hdg_err=np.rad2deg(h['psi_err']),
                          completed=float(h['completed']), seed=float(s))
            D['ref'] = dict(north=h['ref_pos'][:, 0], east=h['ref_pos'][:, 1], alt=-h['ref_pos'][:, 2], t=h['ref_t'])
        savemat(os.path.join(a.out, f'traj_{t}.mat'), D)

    # Figure 3: reference trajectories
    R = {}
    for t, f in tj.EVAL_TRAJECTORIES.items():
        r = f()
        R[t] = dict(north=r.pos[:, 0], east=r.pos[:, 1], alt=-r.pos[:, 2], duration=r.duration,
                    maxbank=np.degrees(abs(r.phi).max()))
    savemat(os.path.join(a.out, 'references.mat'), R)

    # Figure 9: learning curves (all five seeds)
    L = {}
    for alg in ALG:
        logs = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.runs, f'{alg}_s*', 'eval_log.csv')))]
        n = min(len(l) for l in logs)
        L[alg] = dict(steps=np.mean([l['env_steps'].values[:n] for l in logs], 0) / 1000,
                      ret=np.stack([l['mean_ret_norm'].values[:n] for l in logs], 1),
                      rmse=np.stack([l['mean_rmse3d'].values[:n] for l in logs], 1))
    savemat(os.path.join(a.out, 'learning.mat'), L)

    # Figure 10: cross-trajectory summary (mean and SD over seeds)
    N = json.load(open(a.numbers))
    S = {}
    for alg in ALG + ['PID']:
        def g(m):
            return np.array([[N['traj'][t][alg][m][0] if N['traj'][t][alg][m][0] is not None else np.nan,
                              N['traj'][t][alg][m][1] if N['traj'][t][alg][m][1] is not None else 0] for t in T])

        def inc(c):
            return np.array([[N['inc_' + c][alg][t][0], N['inc_' + c][alg][t][1] or 0] for t in T])

        S[alg] = dict(rmse=g('rmse3d'), hdg=g('rmse_psi'), coup=g('coupling'), param=inc('parametric'), wind=inc('wind'),
                      conv=np.array(N['conv'][alg]['all']) if alg != 'PID' else np.array([np.nan, 0]))
    savemat(os.path.join(a.out, 'summary.mat'), S)
    print('written:', sorted(os.listdir(a.out)))


if __name__ == '__main__':
    main()
