"""Evaluate trained policies (and the PID baseline) on the five trajectories and three conditions.

Example: python evaluate.py --runs runs --seeds 0 1 2 3 4 --n-stochastic 10 --out results
Common random numbers: episode j of trajectory i under condition c uses the same disturbance
realisation for every algorithm and seed, so differences come from the controllers only."""
import argparse, os, json, time
import numpy as np
import torch
from nasnas.env import NasnasEnv, CONDITIONS
from nasnas import trajectories as tj, agents as A, metrics as MT
from nasnas.dynamics import rot_b2e
from nasnas.baseline import CascadedPID

ALGOS = ['DDPG', 'TD3', 'SAC', 'PPO', 'MATD3']


def rollout(env, controller, ref, cond, seed, repeat=1):
    rng = np.random.default_rng(seed)
    o = env.reset(ref, cond, rng=rng)
    if hasattr(controller, 'reset'): controller.reset()
    H = {k: [] for k in ('t', 'pos', 'pos3d', 'vert', 'cross', 'along', 'psi_err', 'course_err', 'Verr',
                         'phi', 'alt', 'psi', 'cmd')}
    done = False; te = False
    while not done:
        if env.k % repeat == 0:
            a = controller(o)
        o, r, te, tr, info = env.step(a)
        e = env._e; x = env.x
        vg = rot_b2e(x[6], x[7], x[8]) @ x[3:6]
        dvg = env.ref.pos[min(env.k + 1, env.ref.n - 1)] - env.ref.pos[env.k]
        course_err = tj.wrap(np.arctan2(vg[1], vg[0]) - np.arctan2(dvg[1], dvg[0]))
        H['t'].append(env.k * env.dt); H['pos'].append(x[0:3].copy()); H['pos3d'].append(e['pos3d'])
        H['vert'].append(e['vert']); H['cross'].append(e['cross']); H['along'].append(e['along'])
        H['psi_err'].append(e['psi']); H['course_err'].append(course_err); H['Verr'].append(e['Verr'])
        H['phi'].append(x[6]); H['alt'].append(-x[2]); H['psi'].append(x[8]); H['cmd'].append(env.last_cmd)
        done = te or tr
    H = {k: np.array(v) for k, v in H.items()}
    H['completed'] = not te; H['reason'] = info['why']
    return H


def controller_for(algo, agent, env):
    if algo == 'PID':
        pid = CascadedPID(env)
        f = lambda o: pid.act(); f.reset = pid.reset
        return f
    if algo in ('MATD3', 'TD3M'):
        return lambda o: agent.policy(*env.local_obs())
    return lambda o: agent.policy(o)


def latency(algo, agent, n=10000, warm=1000):
    torch.set_num_threads(1)
    from nasnas.env import OBS_DIM, OBS_L, OBS_D
    o = np.zeros(OBS_DIM, np.float32); oL = np.zeros(OBS_L, np.float32); oD = np.zeros(OBS_D, np.float32)
    call = (lambda: agent.policy(oL, oD)) if algo in ('MATD3', 'TD3M') else (lambda: agent.policy(o))
    for _ in range(warm): call()
    t = time.perf_counter()
    for _ in range(n): call()
    return (time.perf_counter() - t) / n * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--algos', nargs='+', default=ALGOS + ['PID'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--n-stochastic', type=int, default=10, help='episodes per parametric / wind condition')
    ap.add_argument('--out', default='results')
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, 'histories'), exist_ok=True)
    rows = []; lat = {}
    names = list(tj.EVAL_TRAJECTORIES)
    for algo in args.algos:
        seeds = [0] if algo == 'PID' else args.seeds
        for s in seeds:
            ctl = 'surface'
            if algo != 'PID':
                cfg = os.path.join(args.runs, f'{algo}_s{s}', 'config.json')
                ctl = json.load(open(cfg)).get('control', 'surface') if os.path.exists(cfg) else 'surface'
            env = NasnasEnv(0, control=ctl)
            agent = None
            if algo != 'PID':
                path = os.path.join(args.runs, f'{algo}_s{s}', 'final.pt')
                if not os.path.exists(path):
                    print('missing', path); continue
                agent = A.load(algo, path, 'cpu')
                if s == seeds[0]:
                    lat[algo] = latency(algo, agent)
            ctrl = controller_for(algo, agent, env)
            rep = 1
            if algo != 'PID':
                cfg = os.path.join(args.runs, f'{algo}_s{s}', 'config.json')
                rep = json.load(open(cfg)).get('action_repeat', 1) if os.path.exists(cfg) else 1
            for i, name in enumerate(names):
                ref = tj.EVAL_TRAJECTORIES[name]()
                for cond in CONDITIONS:
                    neps = 1 if cond == 'nominal' else args.n_stochastic
                    for j in range(neps):
                        H = rollout(env, ctrl, ref, cond, seed=100000 + 1000 * i + 100 * CONDITIONS.index(cond) + j, repeat=rep)
                        m = MT.compute(H, ref)
                        rows.append(dict(algo=algo, seed=s, traj=name, cond=cond, ep=j, **m))
                        if j == 0 and cond in ('nominal', 'wind'):
                            np.savez_compressed(os.path.join(args.out, 'histories', f'{algo}_s{s}_{name}_{cond}.npz'),
                                                ref_pos=ref.pos, ref_t=ref.t, **{k: v for k, v in H.items() if isinstance(v, np.ndarray)},
                                                completed=H['completed'])
            print(f'evaluated {algo} seed {s}', flush=True)
    import csv
    with open(os.path.join(args.out, 'episodes.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(lat, open(os.path.join(args.out, 'latency_ms.json'), 'w'), indent=1)
    print('latency (ms, CPU single thread, batch 1):', {k: round(v, 3) for k, v in lat.items()})


if __name__ == '__main__':
    main()
