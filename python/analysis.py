"""Aggregate evaluation results into the manuscript tables and run the statistics.

Example: python analysis.py --results results --runs runs --out results/tables
Writes CSV tables (Tables 18-30 equivalents), convergence statistics and stats_report.md."""
import argparse, os, json
import numpy as np
import pandas as pd
from scipy import stats

ALGOS = ['DDPG', 'TD3', 'SAC', 'PPO', 'MATD3']
TRAJ = ['straight', 'lawnmower', 'spiral', 'figure8', 'helix']
METRICS = ['rmse3d', 'rmse_z', 'rmse_psi', 'rmse_course', 'settling', 'max_dev', 'control_tv', 'coupling', 'completed']


def fmt(m, s, d=2):
    return f'{m:.{d}f} ± {s:.{d}f}' if np.isfinite(s) else f'{m:.{d}f}'


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); prev = 0
    for i, k in enumerate(o):
        prev = max(prev, min(1.0, (m - i) * p[k])); adj[k] = prev
    return adj


def convergence(runs, algo, seeds, threshold):
    """N_conv (90 % of own final normalised return), plus steps / episodes / hours to a common RMSE threshold."""
    out = []
    for s in seeds:
        f = os.path.join(runs, f'{algo}_s{s}', 'eval_log.csv')
        if not os.path.exists(f): continue
        d = pd.read_csv(f)
        R = d['mean_ret_norm'].values; R0 = R[0]; Rf = np.mean(R[-5:])
        target = R0 + 0.9 * (Rf - R0)
        i = int(np.argmax(R >= target))
        j = np.where(d['mean_rmse3d'].values <= threshold)[0]
        out.append(dict(algo=algo, seed=s, n_conv=d['episode'][i], steps_conv=d['env_steps'][i], hours_conv=d['wall_s'][i] / 3600,
                        ep_thr=d['episode'][j[0]] if len(j) else np.nan, steps_thr=d['env_steps'][j[0]] if len(j) else np.nan,
                        hours_thr=d['wall_s'][j[0]] / 3600 if len(j) else np.nan, final_rmse=d['mean_rmse3d'].values[-1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--runs', default='runs')
    ap.add_argument('--out', default=None); ap.add_argument('--threshold', type=float, default=2.0,
                                                           help='common RMSE threshold (m) for convergence comparison')
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, 'tables'); os.makedirs(out, exist_ok=True)
    df = pd.read_csv(os.path.join(a.results, 'episodes.csv'))
    algos = [x for x in ALGOS + ['PID'] if x in df.algo.unique()]
    # per-seed values: mean over evaluation episodes
    ps = df.groupby(['algo', 'seed', 'traj', 'cond'])[METRICS].mean().reset_index()
    rep = ['# Statistical report\n']

    # Tables 18-22: per trajectory, nominal condition
    for t in TRAJ:
        sub = ps[(ps.traj == t) & (ps.cond == 'nominal')]
        rows = []
        for al in algos:
            x = sub[sub.algo == al]
            rows.append({'Algorithm': al, **{mt: fmt(x[mt].mean(), x[mt].std(ddof=1) if len(x) > 1 else np.nan) for mt in METRICS}})
        pd.DataFrame(rows).to_csv(os.path.join(out, f'table_{t}_nominal.csv'), index=False)
    # Tables 23 / 24 and robustness 27 / 28
    def cross(metric, cond, name, d=2):
        rows = []
        for al in algos:
            r = {'Algorithm': al}; per_seed_avg = None
            for t in TRAJ:
                x = ps[(ps.algo == al) & (ps.traj == t) & (ps.cond == cond)].set_index('seed')[metric]
                r[t] = fmt(x.mean(), x.std(ddof=1) if len(x) > 1 else np.nan, d)
                per_seed_avg = x if per_seed_avg is None else per_seed_avg + x
            per_seed_avg = per_seed_avg / len(TRAJ)
            r['Average'] = fmt(per_seed_avg.mean(), per_seed_avg.std(ddof=1) if len(per_seed_avg) > 1 else np.nan, d)
            rows.append(r)
        pd.DataFrame(rows).to_csv(os.path.join(out, name), index=False)
    cross('rmse3d', 'nominal', 'table_rmse3d_cross.csv')
    cross('coupling', 'nominal', 'table_coupling_cross.csv', 1)
    cross('rmse_psi', 'nominal', 'table_heading_cross.csv')
    cross('completed', 'wind', 'table_completion_wind.csv')
    for cond in ('parametric', 'wind'):
        rows = []
        for al in algos:
            r = {'Algorithm': al}; acc = []
            for t in TRAJ:
                nom = ps[(ps.algo == al) & (ps.traj == t) & (ps.cond == 'nominal')].set_index('seed')['rmse3d']
                dis = ps[(ps.algo == al) & (ps.traj == t) & (ps.cond == cond)].set_index('seed')['rmse3d']
                inc = 100 * (dis - nom) / nom; acc.append(inc)
                r[t] = fmt(inc.mean(), inc.std(ddof=1) if len(inc) > 1 else np.nan, 1)
            avg = sum(acc) / len(acc)
            r['Average'] = fmt(avg.mean(), avg.std(ddof=1) if len(avg) > 1 else np.nan, 1)
            rows.append(r)
        pd.DataFrame(rows).to_csv(os.path.join(out, f'table_robustness_{cond}.csv'), index=False)

    # Statistics on per-seed average 3D RMSE (nominal), paired by seed
    avg = ps[ps.cond == 'nominal'].groupby(['algo', 'seed'])['rmse3d'].mean().unstack(0)
    rl = [x for x in ALGOS if x in avg.columns]
    pairs = [('MATD3', b) for b in ['DDPG', 'TD3', 'SAC', 'PPO'] if 'MATD3' in rl and b in rl]
    srows = []
    for x, y in pairs + ([('TD3', 'SAC')] if 'TD3' in rl and 'SAC' in rl else []):
        d = (avg[x] - avg[y]).dropna(); n = len(d)
        if n < 2:
            continue
        t_, p_ = stats.ttest_rel(avg[x].loc[d.index], avg[y].loc[d.index])
        se = d.std(ddof=1) / np.sqrt(n); tc = stats.t.ppf(0.975, n - 1)
        w = stats.ttest_ind(avg[x].dropna(), avg[y].dropna(), equal_var=False)
        srows.append(dict(comparison=f'{x} vs. {y}', mean_diff=d.mean(), t=t_, df=n - 1, p=p_,
                          ci_low=d.mean() - tc * se, ci_high=d.mean() + tc * se, dz=d.mean() / d.std(ddof=1),
                          p_welch_unpaired=w.pvalue))
    st = pd.DataFrame(srows)
    if len(st):
        fam = st.comparison.str.startswith('MATD3')
        st.loc[fam, 'p_holm'] = holm(st.loc[fam, 'p'])
        st.to_csv(os.path.join(out, 'table_stats.csv'), index=False)
        rep.append(st.round(4).to_markdown(index=False))

    # Convergence
    conv = []
    seeds = sorted(df.seed.unique())
    for al in ALGOS:
        conv += convergence(a.runs, al, seeds, a.threshold)
    if conv:
        cv = pd.DataFrame(conv); cv.to_csv(os.path.join(out, 'convergence_per_seed.csv'), index=False)
        g = cv.groupby('algo').agg(['mean', 'std']).round(2)
        g.to_csv(os.path.join(out, 'convergence_summary.csv'))
        rep.append('\n## Convergence (mean, std over seeds)\n'); rep.append(g.to_markdown())
    lat = os.path.join(a.results, 'latency_ms.json')
    if os.path.exists(lat):
        rep.append('\n## Inference latency (ms, CPU single thread, batch 1)\n' + json.dumps(json.load(open(lat)), indent=1))
    open(os.path.join(out, 'stats_report.md'), 'w').write('\n\n'.join(rep))
    print('\n\n'.join(rep))


if __name__ == '__main__':
    main()
