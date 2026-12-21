"""Multi-criteria profile of the controllers (manuscript Section 6.5, Table 34, Figure 12).
Twelve criteria, each with its own direction, are evaluated for PID, DDPG, TD3 (2e5 and 1e6 agent steps), SAC,
PPO (2e5 and 2e6 agent steps) and MATD3. Each controller is ranked per criterion, and the non-dominated (Pareto)
set is determined over the criteria available for all controllers.
Inputs : results/, results_long/, results_extra/numbers_extra.json, results/numbers.json
Output : results_extra/profile.json and (with --mat) <dir>/profile.mat for plot_profile_figure.m
Usage  : python calc_profile.py [--mat ../matlab/data]
"""
import argparse, json, os
import numpy as np
import pandas as pd

C = ['PID', 'DDPG', 'TD3', 'TD3-1M', 'SAC', 'PPO', 'PPO-2M', 'MATD3']
LABEL = {'PID': 'PID', 'DDPG': 'DDPG', 'TD3': 'TD3 (2×10^5)', 'TD3-1M': 'TD3 (1×10^6)', 'SAC': 'SAC',
         'PPO': 'PPO (2×10^5)', 'PPO-2M': 'PPO (2×10^6)', 'MATD3': 'MATD3'}
# ASCII/TeX versions for the MATLAB figure ('|' separates the two lines of a column label)
TEX_LABEL = {'PID': 'PID', 'DDPG': 'DDPG', 'TD3': 'TD3|(2\\times10^{5})', 'TD3-1M': 'TD3|(1\\times10^{6})', 'SAC': 'SAC',
             'PPO': 'PPO|(2\\times10^{5})', 'PPO-2M': 'PPO|(2\\times10^{6})', 'MATD3': 'MATD3'}
TEX_UNIT = {'×10^3': '\\times10^{3}', 's^-1': 's^{-1}'}
# name, unit, direction (+1 higher is better, -1 lower is better)
CRIT = [('Nominal 3D RMSE', 'm', -1), ('Nominal completion', '%', +1), ('RMSE increase, parametric', '%', -1),
        ('Wind 3D RMSE', 'm', -1), ('Wind completion', '%', +1), ('Seed-to-seed variation (CV)', '%', -1),
        ('Agent steps to 10 m', '×10^3', -1), ('Coupling rejection', '%', +1), ('Vertical RMSE', 'm', -1),
        ('Control effort', 's^-1', -1), ('Training time per run', 'h', -1), ('Inference latency', 'ms', -1)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mat', default=None); a = ap.parse_args()
    X = json.load(open('results_extra/numbers_extra.json')); N = json.load(open('results/numbers.json'))
    lat = json.load(open('results/latency_ms.json')); lat_long = json.load(open('results_long/latency_ms.json'))
    A = X['avg']
    V = {}
    for c in C:
        n, w = A[c]['nominal'], A[c]['wind']
        seeds = X['seed_avg'].get(c)
        cv = 100 * np.std(seeds, ddof=1) / np.mean(seeds) if seeds else np.nan
        if c in X['inc']:
            inc = X['inc'][c]['parametric'][0]
        else:   # PID: mean of the per-trajectory percentage increases, as in the robustness table
            inc = float(np.mean([100 * (N['rmse_parametric'][c][t][0] - N['rmse_nominal'][c][t][0]) / N['rmse_nominal'][c][t][0]
                                 for t in N['traj']]))
        if c == 'PID':
            thr, th, la = np.nan, np.nan, np.nan
        else:
            t = X['thr10'].get(c)
            thr = t['ms'][0] if t and t['reached'] == t['runs'] else np.inf   # not reached by every run
            th = N['train_h'][c][0] if c in N['train_h'] else X['train_h'][c][0]
            base = c.split('-')[0]
            la = lat[base]   # same network for both budgets: latency from the main benchmark measurement
        V[c] = [n['rmse3d'][0], 100 * n['completed'][0], inc, w['rmse3d'][0], 100 * w['completed'][0], cv, thr,
                n['coupling'][0], n['rmse_z'][0], n['control_tv'][0], th, la]
    M = np.array([V[c] for c in C], float)
    # ranks per criterion (1 = best); controllers without a value are not ranked; ties share the best rank
    R = np.full(M.shape, np.nan)
    for j, (_, _, d) in enumerate(CRIT):
        col = M[:, j]; ok = ~np.isnan(col)
        key = -d * col[ok]
        R[ok, j] = [1 + np.sum(key < k - 1e-9) for k in key]
    # Pareto analysis over the criteria defined for every controller (all except seed variation, steps, cost, latency)
    full = [j for j in range(len(CRIT)) if not np.isnan(M[:, j]).any() and not np.isinf(M[:, j]).any()]

    def dominated(i, idx, cols):
        for k in idx:
            if k == i:
                continue
            better_eq = all(-CRIT[j][2] * M[k, j] <= -CRIT[j][2] * M[i, j] + 1e-9 for j in cols)
            strictly = any(-CRIT[j][2] * M[k, j] < -CRIT[j][2] * M[i, j] - 1e-9 for j in cols)
            if better_eq and strictly:
                return C[k]
        return None
    par_all = {C[i]: dominated(i, range(len(C)), full) for i in range(len(C))}
    drl = [i for i, c in enumerate(C) if c != 'PID']
    cols_drl = [j for j in range(len(CRIT)) if not np.isnan(M[drl, j]).any()]
    Md = M.copy(); Md[np.isinf(Md)] = 1e9
    M_backup = M.copy(); M[:] = Md
    par_drl = {C[i]: dominated(i, drl, cols_drl) for i in drl}
    M[:] = M_backup
    firsts = {c: int(np.nansum(R[i] == 1)) for i, c in enumerate(C)}
    top2 = {c: int(np.nansum(R[i] <= 2)) for i, c in enumerate(C)}
    out = dict(controllers=C, labels=[LABEL[c] for c in C], criteria=[c[0] for c in CRIT], units=[c[1] for c in CRIT],
               direction=[c[2] for c in CRIT], values=np.where(np.isfinite(M), M, None).tolist(),
               not_reached=np.isinf(M).tolist(), ranks=np.where(np.isnan(R), None, R).tolist(),
               pareto_criteria=[CRIT[j][0] for j in full], dominated_by_all=par_all,
               pareto_criteria_drl=[CRIT[j][0] for j in cols_drl], dominated_by_drl=par_drl, firsts=firsts, top2=top2)
    os.makedirs('results_extra', exist_ok=True)
    json.dump(out, open('results_extra/profile.json', 'w'), indent=1)
    if a.mat:
        from scipy.io import savemat
        savemat(os.path.join(a.mat, 'profile.mat'), dict(values=np.where(np.isfinite(M), M, np.nan), ranks=np.nan_to_num(R, nan=0),
                not_reached=np.isinf(M).astype(float), labels=np.array([TEX_LABEL[c] for c in C], dtype=object),
                criteria=np.array([f'{c[0]} ({TEX_UNIT.get(c[1], c[1])})' for c in CRIT], dtype=object)))
    np.set_printoptions(linewidth=200, suppress=True)
    for i, c in enumerate(C):
        print(f'{c:7}', ' '.join(f'{v:9.3f}({"-" if np.isnan(r) else int(r)})' for v, r in zip(M[i], R[i])))
    print('Pareto (all, criteria:', out['pareto_criteria'], '):', par_all)
    print('Pareto (DRL, criteria:', out['pareto_criteria_drl'], '):', par_drl)
    print('rank-1 counts', firsts, '\ntop-2 counts', top2)


if __name__ == '__main__':
    main()
