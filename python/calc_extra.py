"""Statistics for the additional experiments: TD3 trained for 1M agent steps, PPO trained for 2M agent steps
(runs_long, results_long) and the single-agent TD3 with the MATD3 observations, reward and capacity, TD3-M
(runs_abl, results_abl). They are compared with the 200k-step runs (runs, results).
Output: results_extra/numbers_extra.json.  Usage: python calc_extra.py   (after evaluate.py on runs_long and runs_abl)
"""
import pandas as pd, numpy as np, json, glob, os
from scipy import stats
from analysis import convergence


def finished(run_dir):
    """True when the run reached its step budget (final.pt is also written during training)."""
    cfg = json.load(open(os.path.join(run_dir, 'config.json')))
    return pd.read_csv(os.path.join(run_dir, 'eval_log.csv'))['env_steps'].values[-1] >= cfg['max_steps'] - 1000

T = ['straight', 'lawnmower', 'spiral', 'figure8', 'helix']
M = ['rmse3d', 'rmse_z', 'rmse_psi', 'settling', 'max_dev', 'control_tv', 'coupling', 'completed']
base = pd.read_csv('results/episodes.csv')
parts = [base]
if os.path.exists('results_long/episodes.csv'):
    lg = pd.read_csv('results_long/episodes.csv'); lg['algo'] = lg['algo'].map({'TD3': 'TD3-1M', 'PPO': 'PPO-2M'}); parts.append(lg)
if os.path.exists('results_abl/episodes.csv'):
    ab = pd.read_csv('results_abl/episodes.csv'); ab['algo'] = 'TD3-M'; parts.append(ab)
d = pd.concat(parts, ignore_index=True)
ps = d.groupby(['algo', 'seed', 'traj', 'cond'])[M].mean().reset_index()
A = [a for a in ['DDPG', 'TD3', 'SAC', 'PPO', 'MATD3', 'TD3-1M', 'PPO-2M', 'TD3-M', 'PID'] if a in set(ps.algo)]


def ms(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return [float(np.mean(x)) if len(x) else None, float(np.std(x, ddof=1)) if len(x) > 1 else None]


out = {'algos': A}
avg = ps.groupby(['algo', 'seed', 'cond'])[M].mean().reset_index()
out['avg'] = {a: {c: {m: ms(avg[(avg.algo == a) & (avg.cond == c)][m]) for m in M}
                  for c in ['nominal', 'parametric', 'wind']} for a in A}
out['rmse_nominal'] = {a: {t: ms(ps[(ps.algo == a) & (ps.traj == t) & (ps.cond == 'nominal')]['rmse3d']) for t in T} for a in A}
out['comp_nominal'] = {a: {t: ms(ps[(ps.algo == a) & (ps.traj == t) & (ps.cond == 'nominal')]['completed']) for t in T} for a in A}


def inc(a, c):
    n = ps[(ps.algo == a) & (ps.cond == 'nominal')].groupby('seed')['rmse3d'].apply(list)
    x = ps[(ps.algo == a) & (ps.cond == c)].groupby('seed')['rmse3d'].apply(list)
    return [float(np.mean([100 * (xi - ni) / ni for xi, ni in zip(x[s], n[s])])) for s in n.index]


out['inc'] = {a: {c: ms(inc(a, c)) for c in ['parametric', 'wind']} for a in A if a != 'PID'}

# learning curves, convergence and training time of the new runs
RUNS = {'TD3-1M': 'runs_long/TD3_s*', 'PPO-2M': 'runs_long/PPO_s*', 'TD3-M': 'runs_abl/TD3M_s*'}
# wall-clock training time is reported only for runs executed as in the main benchmark (two runs sharing the two CPU
# cores); TD3 seeds 2-4 and PPO seed 4 shared the cores with two other runs and are slower for that reason only
SAME = {'TD3-1M': (0, 1), 'PPO-2M': (0, 1, 2, 3), 'TD3-M': (0, 1, 2, 3, 4)}
out['conv'] = {}; out['train_h'] = {}; out['ret_at'] = {}
for a, g in RUNS.items():
    cv, th, ra = [], [], {}
    for f in sorted(glob.glob(g + '/eval_log.csv')):
        if not finished(os.path.dirname(f)):
            continue
        e = pd.read_csv(f); R = e['mean_ret_norm'].values
        tgt = R[0] + 0.9 * (np.mean(R[-3:]) - R[0]); cv.append(e['env_steps'].values[int(np.argmax(R >= tgt))] / 1000)
        if int(os.path.dirname(f).rsplit('_s', 1)[1]) in SAME[a]:
            th.append(pd.read_csv(f.replace('eval_log', 'train_log'))['wall_s'].values[-1] / 3600)
        for k in (200000, 500000, 1000000, 2000000):
            if e['env_steps'].values[-1] >= k:
                ra.setdefault(str(k), []).append(float(R[int(np.argmin(abs(e['env_steps'].values - k)))]))
    out['conv'][a] = ms(cv); out['train_h'][a] = ms(th); out['ret_at'][a] = {k: ms(v) for k, v in ra.items()}
    out['n_seeds_' + a] = len(cv)

# agent steps until the mean evaluation RMSE first reaches 10 m (same definition as for the main runs)
THR = {'MATD3': ('runs', 'MATD3'), 'DDPG': ('runs', 'DDPG'), 'SAC': ('runs', 'SAC'), 'TD3-M': ('runs_abl', 'TD3M'),
       'TD3-1M': ('runs_long', 'TD3'), 'PPO-2M': ('runs_long', 'PPO')}
out['thr10'] = {}
thr = {}
for a, (r, al) in THR.items():
    rows = [z for z in convergence(r, al, [0, 1, 2, 3, 4], 10.0) if finished(os.path.join(r, f'{al}_s{z["seed"]}'))]
    thr[a] = {z['seed']: z['steps_thr'] / 1000 for z in rows}
    v = [x for x in thr[a].values() if not np.isnan(x)]
    out['thr10'][a] = dict(ms=ms(v), reached=len(v), runs=len(rows))
x = np.array([thr['MATD3'][s] for s in range(5)]); y = np.array([thr['TD3-M'].get(s, np.nan) for s in range(5)])
if not np.isnan(y).any():
    t, p = stats.ttest_rel(x, y)
    out['thr10_test'] = dict(cmp='MATD3 vs. TD3-M', diff=float(np.mean(x - y)), t=float(t), p=float(p), per_seed=[float(z) for z in x - y])

# paired t-tests on the per-seed 3D RMSE averaged over the five trajectories (nominal), Holm-corrected,
# with the same procedure as the main comparison
av = ps[ps.cond == 'nominal'].groupby(['algo', 'seed'])['rmse3d'].mean().unstack(0)


def pair(x, y):
    dd = (av[x] - av[y]).dropna(); n = len(dd); t, p = stats.ttest_rel(av[x][dd.index], av[y][dd.index])
    se = dd.std(ddof=1) / np.sqrt(n); tc = stats.t.ppf(.975, n - 1)
    return dict(cmp=f'{x} vs. {y}', n=n, diff=float(dd.mean()), t=float(t), p=float(p),
                lo=float(dd.mean() - tc * se), hi=float(dd.mean() + tc * se), dz=float(dd.mean() / dd.std(ddof=1)))


def holm(ps_):
    o = np.argsort(ps_); m = len(ps_); adj = np.empty(m); prev = 0
    for i, k in enumerate(o):
        prev = max(prev, min(1, (m - i) * ps_[k])); adj[k] = prev
    return adj


fam = [(x, y) for x, y in [('MATD3', 'TD3-M'), ('TD3-M', 'TD3'), ('TD3-1M', 'TD3'), ('PPO-2M', 'PPO'),
                           ('TD3-1M', 'MATD3'), ('TD3-1M', 'SAC')] if x in av and y in av]
r = [pair(x, y) for x, y in fam]
for z, h in zip(r, holm([z['p'] for z in r])):
    z['holm'] = float(h)
out['stats'] = r
# paired t-tests MATD3 vs. TD3-M on other per-seed nominal averages (coupling rejection, altitude error)
for m in ['coupling', 'rmse_z', 'control_tv']:
    am = ps[ps.cond == 'nominal'].groupby(['algo', 'seed'])[m].mean().unstack(0)
    if 'TD3-M' in am:
        t, p = stats.ttest_rel(am['MATD3'], am['TD3-M'])
        out['abl_' + m] = dict(diff=float((am['MATD3'] - am['TD3-M']).mean()), t=float(t), p=float(p))
out['seed_avg'] = {a: [float(v) for v in av[a].dropna().values] for a in A if a != 'PID'}
os.makedirs('results_extra', exist_ok=True)
json.dump(out, open('results_extra/numbers_extra.json', 'w'), indent=0)

f = lambda v, k=2: '–' if v[0] is None else (f'{v[0]:.{k}f} ± {v[1]:.{k}f}' if v[1] is not None else f'{v[0]:.{k}f}')
print('algo | nominal RMSE | param | wind | completion nominal | param inc % | wind inc %')
for a in A:
    print(a, *[f(out['avg'][a][c]['rmse3d']) for c in ['nominal', 'parametric', 'wind']],
          f(out['avg'][a]['nominal']['completed']), *(f(out['inc'][a][c], 1) for c in ['parametric', 'wind']) if a in out['inc'] else '')
print('per-trajectory nominal RMSE'); [print(a, {t: f(out['rmse_nominal'][a][t]) for t in T}) for a in A]
print('completion'); [print(a, {t: f(out['comp_nominal'][a][t]) for t in T}) for a in A]
print('conv k-steps', {a: f(v, 1) for a, v in out['conv'].items()}, 'train h', {a: f(v) for a, v in out['train_h'].items()})
print('return at budgets', out['ret_at'])
print('steps to 10 m (k)', {a: (f(v['ms'], 1), v['reached'], v['runs']) for a, v in out['thr10'].items()}, out.get('thr10_test'))
for z in r:
    print(z['cmp'], ' '.join(f'{k}={v:.4f}' for k, v in z.items() if k not in ('cmp', 'n')), 'n=', z['n'])
print('ablation, other metrics', {m: out.get('abl_' + m) for m in ['coupling', 'rmse_z', 'control_tv']})
print('seed avgs', {a: [round(x, 2) for x in v] for a, v in out['seed_avg'].items()})
