"""Exports the learning curves of the additional experiments for MATLAB (Figure 11).
Inputs : runs/ (200k-step runs), runs_long/ (TD3 1M and PPO 2M steps), runs_abl/ (TD3-M)
Output : <outdir>/extra.mat
Usage  : python export_extra_data.py --out ../matlab/data
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.io import savemat

GROUPS = {'TD3_200k': 'runs/TD3_s*', 'TD3_1M': 'runs_long/TD3_s*', 'PPO_200k': 'runs/PPO_s*',
          'PPO_2M': 'runs_long/PPO_s*', 'MATD3': 'runs/MATD3_s*', 'TD3M': 'runs_abl/TD3M_s*'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='../matlab/data')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L = {}
    for key, pattern in GROUPS.items():
        logs = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(pattern, 'eval_log.csv')))
                if os.path.exists(os.path.join(os.path.dirname(f), 'final.pt'))]
        n = min(len(l) for l in logs)
        L[key] = dict(steps=np.mean([l['env_steps'].values[:n] for l in logs], 0) / 1000,
                      ret=np.stack([l['mean_ret_norm'].values[:n] for l in logs], 1),
                      rmse=np.stack([l['mean_rmse3d'].values[:n] for l in logs], 1))
        print(key, 'seeds:', len(logs), 'points:', n)
    savemat(os.path.join(a.out, 'extra.mat'), L)


if __name__ == '__main__':
    main()
