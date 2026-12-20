"""DDPG, TD3, SAC, PPO and MATD3 (manuscript Section 3, Tables 4-5), and TD3-M, the single-agent
ablation of MATD3 (Section 5.11).
Shared: two hidden layers of 256 ReLU units, Xavier-uniform initialisation, Adam, gamma = 0.99."""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GAMMA = 0.99
HID = 256
PREACT_PEN = 1e-2   # penalty on pre-tanh actor outputs (prevents tanh saturation lock)


def mlp(i, o, out_act=None, small_out=False, hid=None):
    """Xavier-uniform hidden layers. With small_out=True the output layer is initialised U(-3e-3, 3e-3),
    as in Lillicrap et al. (DDPG), so that untrained policies start close to the trim action."""
    h = hid or HID
    layers = [nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o)]
    if out_act is not None:
        layers.append(out_act)
    net = nn.Sequential(*layers)
    lin = [m for m in net if isinstance(m, nn.Linear)]
    for m in lin:
        nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    if small_out:
        nn.init.uniform_(lin[-1].weight, -3e-3, 3e-3); nn.init.uniform_(lin[-1].bias, -3e-3, 3e-3)
    return net


def soft_update(tgt, src, tau):
    with torch.no_grad():
        for pt, ps in zip(tgt.parameters(), src.parameters()):
            pt.mul_(1 - tau).add_(tau * ps)


def n_params(*nets):
    return sum(p.numel() for n in nets for p in n.parameters())


class Replay:
    def __init__(self, dims, size=1_000_000):
        self.size, self.ptr, self.n = size, 0, 0
        self.buf = {k: np.zeros((size, d), dtype=np.float32) for k, d in dims.items()}

    def add(self, **kw):
        for k, v in kw.items():
            self.buf[k][self.ptr] = v
        self.ptr = (self.ptr + 1) % self.size; self.n = min(self.n + 1, self.size)

    def sample(self, B, device):
        idx = np.random.randint(0, self.n, B)
        return {k: torch.as_tensor(v[idx], device=device) for k, v in self.buf.items()}


# ----------------------------------------------------------------------------- DDPG / TD3
class TD3:
    """TD3 (Fujimoto et al. 2018). With twin=False, delay=1, smooth=False it is DDPG (Lillicrap et al. 2016)."""
    name = 'TD3'

    def __init__(self, obs_dim, act_dim, device='cpu', lr_a=3e-4, lr_c=3e-4, tau=0.005,
                 delay=2, target_noise=0.2, noise_clip=0.5, twin=True, smooth=True):
        self.dev, self.tau, self.delay = device, tau, delay
        self.tn, self.nc, self.twin, self.smooth = target_noise, noise_clip, twin, smooth
        self.actor = mlp(obs_dim, act_dim, nn.Tanh(), small_out=True).to(device)
        self.q1 = mlp(obs_dim + act_dim, 1).to(device)
        self.q2 = mlp(obs_dim + act_dim, 1).to(device) if twin else None
        self.actor_t = copy.deepcopy(self.actor); self.q1_t = copy.deepcopy(self.q1)
        self.q2_t = copy.deepcopy(self.q2) if twin else None
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr_a)
        qp = list(self.q1.parameters()) + (list(self.q2.parameters()) if twin else [])
        self.opt_c = torch.optim.Adam(qp, lr=lr_c)
        self.it = 0
        self.act_dim = act_dim

    def act(self, o, sigma=0.0):
        with torch.no_grad():
            a = self.actor(torch.as_tensor(o, device=self.dev).unsqueeze(0))[0].cpu().numpy()
        if sigma > 0:
            a = a + sigma * np.random.randn(self.act_dim)
        return np.clip(a, -1, 1)

    def update(self, b):
        self.it += 1
        o, a, r, o2, d = b['o'], b['a'], b['r'], b['o2'], b['d']
        with torch.no_grad():
            a2 = self.actor_t(o2)
            if self.smooth:
                a2 = (a2 + (torch.randn_like(a2) * self.tn).clamp(-self.nc, self.nc)).clamp(-1, 1)
            x2 = torch.cat([o2, a2], 1)
            qn = self.q1_t(x2)
            if self.twin:
                qn = torch.min(qn, self.q2_t(x2))
            y = r + GAMMA * (1 - d) * qn
        x = torch.cat([o, a], 1)
        lc = F.mse_loss(self.q1(x), y) + (F.mse_loss(self.q2(x), y) if self.twin else 0)
        self.opt_c.zero_grad(); lc.backward(); self.opt_c.step()
        if self.it % self.delay == 0:
            pre = self.actor[:-1](o)                                  # pre-tanh output
            la = -self.q1(torch.cat([o, torch.tanh(pre)], 1)).mean() + PREACT_PEN * pre.pow(2).mean()
            self.opt_a.zero_grad(); la.backward(); self.opt_a.step()
            soft_update(self.actor_t, self.actor, self.tau); soft_update(self.q1_t, self.q1, self.tau)
            if self.twin: soft_update(self.q2_t, self.q2, self.tau)

    def nets(self):
        return dict(actor=self.actor, q1=self.q1, **({'q2': self.q2} if self.twin else {}))

    def policy(self, o):
        return self.act(o, 0.0)


def DDPG(obs_dim, act_dim, device='cpu'):
    ag = TD3(obs_dim, act_dim, device, lr_a=1e-4, lr_c=1e-3, delay=1, twin=False, smooth=False)
    ag.name = 'DDPG'
    return ag


# ----------------------------------------------------------------------------- SAC
class SAC:
    name = 'SAC'

    def __init__(self, obs_dim, act_dim, device='cpu', lr=3e-4, tau=0.005):
        self.dev, self.tau, self.act_dim = device, tau, act_dim
        self.actor = mlp(obs_dim, 2 * act_dim, small_out=True).to(device)
        self.q1 = mlp(obs_dim + act_dim, 1).to(device); self.q2 = mlp(obs_dim + act_dim, 1).to(device)
        self.q1_t = copy.deepcopy(self.q1); self.q2_t = copy.deepcopy(self.q2)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.target_ent = -float(act_dim)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_c = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.opt_al = torch.optim.Adam([self.log_alpha], lr=lr)

    def _dist(self, o):
        mu, ls = self.actor(o).chunk(2, -1)
        ls = ls.clamp(-20, 2)
        return mu, ls.exp()

    def _sample(self, o):
        mu, std = self._dist(o)
        u = mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / std) ** 2 - std.log() - 0.5 * np.log(2 * np.pi)).sum(-1, keepdim=True)
        logp -= torch.log(1 - a.pow(2) + 1e-6).sum(-1, keepdim=True)
        return a, logp

    def act(self, o, sigma=None, deterministic=False):
        with torch.no_grad():
            ot = torch.as_tensor(o, device=self.dev).unsqueeze(0)
            if deterministic:
                a = torch.tanh(self._dist(ot)[0])
            else:
                a, _ = self._sample(ot)
        return a[0].cpu().numpy()

    def policy(self, o):
        return self.act(o, deterministic=True)

    def update(self, b):
        o, a, r, o2, d = b['o'], b['a'], b['r'], b['o2'], b['d']
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, lp2 = self._sample(o2)
            x2 = torch.cat([o2, a2], 1)
            y = r + GAMMA * (1 - d) * (torch.min(self.q1_t(x2), self.q2_t(x2)) - alpha * lp2)
        x = torch.cat([o, a], 1)
        lc = F.mse_loss(self.q1(x), y) + F.mse_loss(self.q2(x), y)
        self.opt_c.zero_grad(); lc.backward(); self.opt_c.step()
        an, lp = self._sample(o)
        xn = torch.cat([o, an], 1)
        la = (alpha * lp - torch.min(self.q1(xn), self.q2(xn))).mean()
        self.opt_a.zero_grad(); la.backward(); self.opt_a.step()
        lal = -(self.log_alpha * (lp.detach() + self.target_ent)).mean()
        self.opt_al.zero_grad(); lal.backward(); self.opt_al.step()
        soft_update(self.q1_t, self.q1, self.tau); soft_update(self.q2_t, self.q2, self.tau)

    def nets(self):
        return dict(actor=self.actor, q1=self.q1, q2=self.q2)


# ----------------------------------------------------------------------------- PPO
class PPO:
    name = 'PPO'

    def __init__(self, obs_dim, act_dim, device='cpu', lr_a=3e-4, lr_c=1e-3, clip=0.2, lam=0.95,
                 epochs=10, batch=256, rollout=4096, c_ent=0.0):
        self.dev, self.clip, self.lam, self.epochs, self.batch = device, clip, lam, epochs, batch
        self.rollout, self.c_ent, self.act_dim = rollout, c_ent, act_dim
        self.actor = mlp(obs_dim, act_dim, small_out=True).to(device)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5, device=device))
        self.vf = mlp(obs_dim, 1).to(device)
        self.opt_a = torch.optim.Adam(list(self.actor.parameters()) + [self.log_std], lr=lr_a)
        self.opt_v = torch.optim.Adam(self.vf.parameters(), lr=lr_c)
        self.clear()

    def clear(self):
        self.mem = {k: [] for k in ('o', 'a', 'logp', 'r', 'v', 'd', 'trunc_v')}

    def act(self, o, sigma=None):
        with torch.no_grad():
            ot = torch.as_tensor(o, device=self.dev).unsqueeze(0)
            mu = self.actor(ot)[0]; std = self.log_std.exp()
            a = mu + std * torch.randn_like(mu)
            logp = (-0.5 * ((a - mu) / std) ** 2 - std.log() - 0.5 * np.log(2 * np.pi)).sum()
            v = self.vf(ot)[0, 0]
        self._last = (a.cpu().numpy(), float(logp), float(v))
        return np.clip(self._last[0], -1, 1)

    def policy(self, o):
        with torch.no_grad():
            return np.clip(self.actor(torch.as_tensor(o, device=self.dev).unsqueeze(0))[0].cpu().numpy(), -1, 1)

    def value(self, o):
        with torch.no_grad():
            return float(self.vf(torch.as_tensor(o, device=self.dev).unsqueeze(0))[0, 0])

    def store(self, o, r, terminated, truncated, o2):
        a, logp, v = self._last
        m = self.mem
        m['o'].append(o); m['a'].append(a); m['logp'].append(logp); m['r'].append(r); m['v'].append(v)
        m['d'].append(1.0 if (terminated or truncated) else 0.0)
        # bootstrap value for time-limit truncation and for the end of a rollout
        m['trunc_v'].append(self.value(o2) if (truncated and not terminated) else 0.0)

    def ready(self):
        return len(self.mem['r']) >= self.rollout

    def update(self, last_obs, last_done):
        m = self.mem
        r = np.array(m['r']); v = np.array(m['v']); d = np.array(m['d']); tv = np.array(m['trunc_v'])
        n = len(r); adv = np.zeros(n); gae = 0.0
        v_next_last = 0.0 if last_done else self.value(last_obs)
        for t in reversed(range(n)):
            if d[t]:
                nv = tv[t]; nonterm = 0.0
            else:
                nv = v[t + 1] if t + 1 < n else v_next_last; nonterm = 1.0
            delta = r[t] + GAMMA * nv - v[t]
            gae = delta + GAMMA * self.lam * nonterm * gae
            adv[t] = gae
        ret = adv + v
        T = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32, device=self.dev)
        o, a, lp0, A, R = T(m['o']), T(m['a']), T(m['logp']), T(adv), T(ret)
        A = (A - A.mean()) / (A.std() + 1e-8)
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.dev)
            for i in range(0, n, self.batch):
                idx = perm[i:i + self.batch]
                mu = self.actor(o[idx]); std = self.log_std.exp()
                lp = (-0.5 * ((a[idx] - mu) / std) ** 2 - std.log() - 0.5 * np.log(2 * np.pi)).sum(-1)
                ratio = (lp - lp0[idx]).exp()
                l1 = ratio * A[idx]; l2 = ratio.clamp(1 - self.clip, 1 + self.clip) * A[idx]
                ent = (0.5 + 0.5 * np.log(2 * np.pi) + self.log_std).sum()
                la = -torch.min(l1, l2).mean() - self.c_ent * ent
                self.opt_a.zero_grad(); la.backward(); self.opt_a.step()
                lv = F.mse_loss(self.vf(o[idx]).squeeze(-1), R[idx])
                self.opt_v.zero_grad(); lv.backward(); self.opt_v.step()
        self.clear()

    def nets(self):
        return dict(actor=self.actor, vf=self.vf)


# ----------------------------------------------------------------------------- MATD3
class MATD3:
    """Two TD3 agents (L: elevator+throttle, D: aileron+rudder) with decentralised actors on local
    observations and centralised twin critics on the global observation and joint action (CTDE).
    Action layout of the joint action: [de, da, dr, dT] as in the single-agent case."""
    name = 'MATD3'
    IDX_L = [0, 3]; IDX_D = [1, 2]

    def __init__(self, obs_dim, obs_L, obs_D, device='cpu', lr=3e-4, tau=0.005, delay=2,
                 target_noise=0.2, noise_clip=0.5):
        self.dev, self.tau, self.delay, self.tn, self.nc = device, tau, delay, target_noise, noise_clip
        self.actor = {'L': mlp(obs_L, 2, nn.Tanh(), small_out=True).to(device), 'D': mlp(obs_D, 2, nn.Tanh(), small_out=True).to(device)}
        self.actor_t = {k: copy.deepcopy(v) for k, v in self.actor.items()}
        self.q = {k: [mlp(obs_dim + 4, 1).to(device), mlp(obs_dim + 4, 1).to(device)] for k in 'LD'}
        self.q_t = {k: [copy.deepcopy(n) for n in v] for k, v in self.q.items()}
        self.opt_a = {k: torch.optim.Adam(self.actor[k].parameters(), lr=lr) for k in 'LD'}
        self.opt_c = {k: torch.optim.Adam(list(self.q[k][0].parameters()) + list(self.q[k][1].parameters()), lr=lr)
                      for k in 'LD'}
        self.it = 0

    def _joint(self, aL, aD):
        return torch.stack([aL[:, 0], aD[:, 0], aD[:, 1], aL[:, 1]], 1)

    def act(self, oL, oD, sigma=0.0):
        with torch.no_grad():
            aL = self.actor['L'](torch.as_tensor(oL, device=self.dev).unsqueeze(0))[0].cpu().numpy()
            aD = self.actor['D'](torch.as_tensor(oD, device=self.dev).unsqueeze(0))[0].cpu().numpy()
        a = np.array([aL[0], aD[0], aD[1], aL[1]])
        if sigma > 0:
            a = a + sigma * np.random.randn(4)
        return np.clip(a, -1, 1)

    def policy(self, oL, oD):
        return self.act(oL, oD, 0.0)

    def update(self, b):
        self.it += 1
        o, a, o2, d = b['o'], b['a'], b['o2'], b['d']
        with torch.no_grad():
            nz = lambda x: (x + (torch.randn_like(x) * self.tn).clamp(-self.nc, self.nc)).clamp(-1, 1)
            a2 = self._joint(nz(self.actor_t['L'](b['oL2'])), nz(self.actor_t['D'](b['oD2'])))
            x2 = torch.cat([o2, a2], 1)
        x = torch.cat([o, a], 1)
        for k, rk in (('L', b['rL']), ('D', b['rD'])):
            with torch.no_grad():
                y = rk + GAMMA * (1 - d) * torch.min(self.q_t[k][0](x2), self.q_t[k][1](x2))
            lc = F.mse_loss(self.q[k][0](x), y) + F.mse_loss(self.q[k][1](x), y)
            self.opt_c[k].zero_grad(); lc.backward(); self.opt_c[k].step()
        if self.it % self.delay == 0:
            for k in 'LD':
                pre = self.actor[k][:-1](b['o' + k])
                aL = torch.tanh(pre) if k == 'L' else a[:, self.IDX_L]
                aD = torch.tanh(pre) if k == 'D' else a[:, self.IDX_D]
                la = -self.q[k][0](torch.cat([o, self._joint(aL, aD)], 1)).mean() + PREACT_PEN * pre.pow(2).mean()
                self.opt_a[k].zero_grad(); la.backward(); self.opt_a[k].step()
            for k in 'LD':
                soft_update(self.actor_t[k], self.actor[k], self.tau)
                for n, nt in zip(self.q[k], self.q_t[k]): soft_update(nt, n, self.tau)

    def nets(self):
        return dict(actor_L=self.actor['L'], actor_D=self.actor['D'], qL1=self.q['L'][0], qL2=self.q['L'][1],
                    qD1=self.q['D'][0], qD2=self.q['D'][1])


class TD3M:
    """Ablation of MATD3: a single TD3 agent given the MATD3 information and capacity.
    Actor input: the MATD3 local observations concatenated, [o_L, o_D] (18-D); critics: the global
    observation (24-D) and the joint action, as the MATD3 critics; reward: mean of the two MATD3 agent
    rewards, 0.5 (r_L + r_D); hidden width 365, so that the parameter count matches MATD3 (431,071 vs 431,624).
    Only the multi-agent decomposition (two actors, two critic pairs, two rewards) differs from MATD3."""
    name = 'TD3M'
    HID_M = 365

    def __init__(self, obs_dim, obs_L, obs_D, device='cpu', lr=3e-4, tau=0.005, delay=2,
                 target_noise=0.2, noise_clip=0.5):
        h = self.HID_M
        self.dev, self.tau, self.delay, self.tn, self.nc = device, tau, delay, target_noise, noise_clip
        self.actor = mlp(obs_L + obs_D, 4, nn.Tanh(), small_out=True, hid=h).to(device)
        self.q1 = mlp(obs_dim + 4, 1, hid=h).to(device); self.q2 = mlp(obs_dim + 4, 1, hid=h).to(device)
        self.actor_t = copy.deepcopy(self.actor); self.q1_t = copy.deepcopy(self.q1); self.q2_t = copy.deepcopy(self.q2)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_c = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.it = 0

    def act(self, oL, oD, sigma=0.0):
        with torch.no_grad():
            oa = torch.as_tensor(np.concatenate([oL, oD]), device=self.dev).unsqueeze(0)
            a = self.actor(oa)[0].cpu().numpy()
        if sigma > 0:
            a = a + sigma * np.random.randn(4)
        return np.clip(a, -1, 1)

    def policy(self, oL, oD):
        return self.act(oL, oD, 0.0)

    def update(self, b):
        self.it += 1
        o, a, o2, d = b['o'], b['a'], b['o2'], b['d']
        oa, oa2 = torch.cat([b['oL'], b['oD']], 1), torch.cat([b['oL2'], b['oD2']], 1)
        r = 0.5 * (b['rL'] + b['rD'])
        with torch.no_grad():
            a2 = (self.actor_t(oa2) + (torch.randn_like(a) * self.tn).clamp(-self.nc, self.nc)).clamp(-1, 1)
            x2 = torch.cat([o2, a2], 1)
            y = r + GAMMA * (1 - d) * torch.min(self.q1_t(x2), self.q2_t(x2))
        x = torch.cat([o, a], 1)
        lc = F.mse_loss(self.q1(x), y) + F.mse_loss(self.q2(x), y)
        self.opt_c.zero_grad(); lc.backward(); self.opt_c.step()
        if self.it % self.delay == 0:
            pre = self.actor[:-1](oa)
            la = -self.q1(torch.cat([o, torch.tanh(pre)], 1)).mean() + PREACT_PEN * pre.pow(2).mean()
            self.opt_a.zero_grad(); la.backward(); self.opt_a.step()
            soft_update(self.actor_t, self.actor, self.tau)
            soft_update(self.q1_t, self.q1, self.tau); soft_update(self.q2_t, self.q2, self.tau)

    def nets(self):
        return dict(actor=self.actor, q1=self.q1, q2=self.q2)


def make(algo, device='cpu'):
    from .env import OBS_DIM, ACT_DIM, OBS_L, OBS_D
    return {'DDPG': lambda: DDPG(OBS_DIM, ACT_DIM, device),
            'TD3': lambda: TD3(OBS_DIM, ACT_DIM, device),
            'SAC': lambda: SAC(OBS_DIM, ACT_DIM, device),
            'PPO': lambda: PPO(OBS_DIM, ACT_DIM, device),
            'MATD3': lambda: MATD3(OBS_DIM, OBS_L, OBS_D, device),
            'TD3M': lambda: TD3M(OBS_DIM, OBS_L, OBS_D, device)}[algo]()


def save(agent, path):
    state = {k: v.state_dict() for k, v in agent.nets().items()}
    if isinstance(agent, PPO):
        state['log_std'] = agent.log_std.detach().cpu()
    torch.save(state, path)


def load(algo, path, device='cpu'):
    ag = make(algo, device)
    st = torch.load(path, map_location=device)
    for k, n in ag.nets().items():
        n.load_state_dict(st[k])
    if isinstance(ag, PPO):
        ag.log_std.data.copy_(st['log_std'])
    return ag
