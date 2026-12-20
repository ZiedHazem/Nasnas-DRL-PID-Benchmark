"""Train one algorithm with one seed.

Example:  python train.py --algo TD3 --seed 0 --episodes 100000 --max-steps 200000 --update-every 2 \
          --eval-every-steps 10000 --prefill 5000 --action-repeat 5 --control attitude --out runs
Outputs:  runs/<ALGO>_s<seed>/{final.pt, train_log.csv, eval_log.csv, config.json}"""
import argparse, json, os, time, csv
import numpy as np
import torch
from nasnas.env import NasnasEnv, curriculum_reference, OBS_DIM, ACT_DIM, OBS_L, OBS_D, MAX_TRACK_ERR
from nasnas import agents as A
from nasnas import trajectories as tj


def evaluate_policy(agent, algo, seed=12345, repeat=1, control='attitude'):
    """Deterministic evaluation on the five trajectories, nominal condition (used for learning curves)."""
    env = NasnasEnv(seed, control=control)
    out = {}
    for name, f in tj.EVAL_TRAJECTORIES.items():
        o = env.reset(f(), 'nominal'); ret_n = ret_raw = 0.0; e2 = []; done = False
        while not done:
            if env.k % repeat == 0:
                a = agent.policy(*env.local_obs()) if algo in ('MATD3', 'TD3M') else agent.policy(o)
            o, r, te, tr, info = env.step(a)
            ret_n += r; ret_raw += info['r_raw']; e2.append(env._e['pos3d'] ** 2); done = te or tr
        # a terminated (crashed / lost-track) flight is charged the termination threshold for the
        # remaining samples, so early crashes cannot produce artificially low RMSE
        if te:
            e2 += [MAX_TRACK_ERR ** 2] * (env.ref.n - 1 - len(e2))
        out[name] = dict(ret_norm=ret_n, ret_raw=ret_raw, rmse3d=float(np.sqrt(np.mean(e2))), completed=not te)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', required=True, choices=['DDPG', 'TD3', 'SAC', 'PPO', 'MATD3', 'TD3M'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--episodes', type=int, default=5000, help='episode budget (upper bound when --max-steps is set)')
    ap.add_argument('--max-steps', type=int, default=0, help='optional cap on environment steps (0 = none)')
    ap.add_argument('--eval-every', type=int, default=100, help='evaluate every N episodes (episode budget)')
    ap.add_argument('--eval-every-steps', type=int, default=0, help='evaluate every N agent steps (step budget)')
    ap.add_argument('--prefill', type=int, default=10000)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--update-every', type=int, default=1, help='gradient updates once every N env steps')
    ap.add_argument('--sigma0', type=float, default=0.2)
    ap.add_argument('--gamma', type=float, default=0.99, help='discount factor (Table 4: 0.99)')
    ap.add_argument('--action-repeat', type=int, default=1,
                    help='hold each action for N simulation steps (1 = 100 Hz agent, as in Table 10)')
    ap.add_argument('--threads', type=int, default=1, help='torch CPU threads per run (avoid oversubscription)')
    ap.add_argument('--control', default='attitude', choices=['attitude', 'surface'],
                    help='attitude: agent commands pitch/bank/sideslip/throttle through an inner loop; surface: direct deflections')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', default='runs')
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    run = os.path.join(args.out, f'{args.algo}_s{args.seed}'); os.makedirs(run, exist_ok=True)
    json.dump(vars(args), open(os.path.join(run, 'config.json'), 'w'), indent=1)
    env = NasnasEnv(args.seed, control=args.control)
    cur_rng = np.random.default_rng(args.seed + 1000)
    A.GAMMA = args.gamma
    agent = A.make(args.algo, args.device)
    offpolicy = args.algo != 'PPO'
    if offpolicy:
        dims = dict(o=OBS_DIM, a=ACT_DIM, r=1, o2=OBS_DIM, d=1)
        if args.algo in ('MATD3', 'TD3M'):
            dims.update(oL=OBS_L, oD=OBS_D, oL2=OBS_L, oD2=OBS_D, rL=1, rD=1)
        buf = A.Replay(dims)
    e_decay = 0.2 * args.episodes                      # episode-based decay, used only without a step budget (Eq. 35)
    tlog = csv.writer(open(os.path.join(run, 'train_log.csv'), 'w', newline=''))
    tlog.writerow(['episode', 'stage', 'trajectory', 'condition', 'steps', 'env_steps', 'wall_s',
                   'ret_norm', 'ret_raw', 'terminated', 'reason', 'sigma'])
    elog = open(os.path.join(run, 'eval_log.csv'), 'w', newline=''); ew = csv.writer(elog)
    names = list(tj.EVAL_TRAJECTORIES)
    ew.writerow(['episode', 'env_steps', 'wall_s'] + [f'{n}_{m}' for n in names for m in ('ret_norm', 'ret_raw', 'rmse3d', 'completed')]
                + ['mean_ret_norm', 'mean_rmse3d'])
    total = 0; t0 = time.time()
    next_eval = args.eval_every_steps
    for ep in range(1, args.episodes + 1):
        # with a step budget, curriculum and exploration advance with the fraction of steps used
        frac = total / args.max_steps if args.max_steps else (ep - 1) / args.episodes
        ref, cond, stage = curriculum_reference(cur_rng, frac)
        o = env.reset(ref, cond)
        oL, oD = env.local_obs()
        sigma = args.sigma0 * np.exp(-frac * args.episodes / e_decay) if args.max_steps else args.sigma0 * np.exp(-(ep - 1) / e_decay)
        R = Rr = 0.0; n = 0; done = False
        pf_sigma = np.random.uniform(0.05, 1.0)        # pre-fill: action magnitude varies per episode
        while not done:
            if args.algo in ('MATD3', 'TD3M'):
                a = agent.act(oL, oD, sigma)
            elif args.algo == 'SAC':
                a = agent.act(o)
            elif args.algo == 'PPO':
                a = agent.act(o)
            else:
                a = agent.act(o, sigma)
            if offpolicy and buf.n < args.prefill:
                a = np.clip(pf_sigma * np.random.randn(ACT_DIM), -1, 1)   # random pre-fill (Section 3.9)
            r = rr = rL = rD = 0.0
            for _ in range(args.action_repeat):
                o2, r1, te, tr, info = env.step(a)
                r += r1; rr += info['r_raw']; rL += info['rL']; rD += info['rD']
                if te or tr: break
            info = dict(info, r_raw=rr, rL=rL, rD=rD)
            oL2, oD2 = env.local_obs()
            if offpolicy:
                kw = dict(o=o, a=a, r=[r], o2=o2, d=[float(te)])
                if args.algo in ('MATD3', 'TD3M'):
                    kw.update(oL=oL, oD=oD, oL2=oL2, oD2=oD2, rL=[info['rL']], rD=[info['rD']])
                buf.add(**kw)
                if buf.n >= max(args.prefill, args.batch) and total % args.update_every == 0:
                    agent.update(buf.sample(args.batch, args.device))
            else:
                agent.store(o, r, te, tr, o2)
                if agent.ready():
                    agent.update(o2, te or tr)
            o, oL, oD = o2, oL2, oD2
            R += r; Rr += info['r_raw']; n += 1; total += 1; done = te or tr
            if args.max_steps and total >= args.max_steps:
                done = True
        tlog.writerow([ep, stage, ref.name, cond, n, total, round(time.time() - t0, 1), round(R, 3), round(Rr, 1),
                       int(te), info['why'], round(sigma, 4)])
        step_eval = args.eval_every_steps and total >= next_eval
        if step_eval:
            next_eval += args.eval_every_steps
        if (not args.eval_every_steps and ep % args.eval_every == 0) or step_eval or ep == args.episodes or (args.max_steps and total >= args.max_steps):
            ev = evaluate_policy(agent, args.algo, repeat=args.action_repeat, control=args.control)
            row = [ep, total, round(time.time() - t0, 1)]
            for nme in names:
                row += [round(ev[nme]['ret_norm'], 2), round(ev[nme]['ret_raw'], 1), round(ev[nme]['rmse3d'], 4), int(ev[nme]['completed'])]
            row += [round(np.mean([ev[k]['ret_norm'] for k in names]), 2), round(np.mean([ev[k]['rmse3d'] for k in names]), 4)]
            ew.writerow(row); elog.flush()
            print(f'[{args.algo} s{args.seed}] ep {ep} steps {total} t {time.time()-t0:.0f}s  eval RMSE3D {row[-1]:.2f} m', flush=True)
            A.save(agent, os.path.join(run, 'final.pt'))
        if args.max_steps and total >= args.max_steps:
            break
    A.save(agent, os.path.join(run, 'final.pt'))


if __name__ == '__main__':
    main()
