"""Computes every statistic and number reported in the paper (tables, text and statistical tests) from
results/episodes.csv, runs/*/eval_log.csv, runs/*/train_log.csv and results/latency_ms.json.
Output: results/numbers.json.  Usage: python calc_numbers.py   (run from this folder after evaluate.py)
"""
import pandas as pd, numpy as np, json, glob, os
from scipy import stats
d=pd.read_csv('results/episodes.csv')
ALG=['DDPG','TD3','SAC','PPO','MATD3']; AP=ALG+['PID']; T=['straight','lawnmower','spiral','figure8','helix']
M=['rmse3d','rmse_z','rmse_psi','settling','max_dev','control_tv','coupling','completed']
ps=d.groupby(['algo','seed','traj','cond'])[M].mean().reset_index()
out={}
def ms(x): x=np.asarray(x,float); x=x[~np.isnan(x)]; return [float(np.mean(x)) if len(x) else None, float(np.std(x,ddof=1)) if len(x)>1 else None]
# per trajectory nominal
out['traj']={t:{a:{m:ms(ps[(ps.algo==a)&(ps.traj==t)&(ps.cond=='nominal')][m]) for m in M} for a in AP} for t in T}
# averages over trajectories per seed
avg=ps.groupby(['algo','seed','cond'])[M].mean().reset_index()
out['avg']={a:{c:{m:ms(avg[(avg.algo==a)&(avg.cond==c)][m]) for m in M} for c in ['nominal','parametric','wind']} for a in AP}
# cross tables
for c in ['nominal','wind','parametric']:
    out['rmse_'+c]={a:{t:ms(ps[(ps.algo==a)&(ps.traj==t)&(ps.cond==c)]['rmse3d']) for t in T} for a in AP}
    out['comp_'+c]={a:{t:ms(ps[(ps.algo==a)&(ps.traj==t)&(ps.cond==c)]['completed']) for t in T} for a in AP}
out['coup']={a:{t:ms(ps[(ps.algo==a)&(ps.traj==t)&(ps.cond=='nominal')]['coupling']) for t in T} for a in AP}
# robustness % increase per seed
def inc(a,t,c):
    n=ps[(ps.algo==a)&(ps.traj==t)&(ps.cond=='nominal')].set_index('seed')['rmse3d']; x=ps[(ps.algo==a)&(ps.traj==t)&(ps.cond==c)].set_index('seed')['rmse3d']
    return (100*(x-n)/n)
for c in ['parametric','wind']:
    out['inc_'+c]={}
    for a in AP:
        per={t:inc(a,t,c) for t in T}
        av=sum(per.values())/len(T)
        out['inc_'+c][a]={**{t:ms(per[t]) for t in T},'avg':ms(av)}
# convergence per trajectory (agent steps to 90% of own final per-traj return) and overall
conv={}; tr={}
for a in ALG:
    conv[a]={t:[] for t in T+['all']}; tr[a]=[]
    for f in sorted(glob.glob(f'runs/{a}_s*/eval_log.csv')):
        e=pd.read_csv(f)
        for t,col in [(t,f'{t}_ret_norm') for t in T]+[('all','mean_ret_norm')]:
            R=e[col].values; tgt=R[0]+0.9*(np.mean(R[-3:])-R[0]); conv[a][t].append(e['env_steps'].values[int(np.argmax(R>=tgt))]/1000)
        tl=pd.read_csv(f.replace('eval_log','train_log')); tr[a].append(tl['wall_s'].values[-1]/3600)
out['conv']={a:{t:ms(v) for t,v in conv[a].items()} for a in ALG}
out['train_h']={a:ms(tr[a]) for a in ALG}
out['latency']=json.load(open('results/latency_ms.json'))
# stats
av=ps[ps.cond=='nominal'].groupby(['algo','seed'])['rmse3d'].mean().unstack(0)
def pair(x,y):
    dd=(av[x]-av[y]); n=len(dd); t,p=stats.ttest_rel(av[x],av[y]); se=dd.std(ddof=1)/np.sqrt(n); tc=stats.t.ppf(.975,n-1)
    return dict(diff=float(dd.mean()),t=float(t),p=float(p),lo=float(dd.mean()-tc*se),hi=float(dd.mean()+tc*se),dz=float(dd.mean()/dd.std(ddof=1)),pw=float(stats.ttest_ind(av[x],av[y],equal_var=False).pvalue))
def holm(ps_):
    o=np.argsort(ps_); m=len(ps_); adj=np.empty(m); prev=0
    for i,k in enumerate(o): prev=max(prev,min(1,(m-i)*ps_[k])); adj[k]=prev
    return adj
f1=[('MATD3',b) for b in ['DDPG','TD3','SAC','PPO']]; f2=[('DDPG','SAC'),('DDPG','TD3'),('SAC','TD3'),('TD3','PPO')]
for name,fam in [('stats1',f1),('stats2',f2)]:
    r=[dict(cmp=f'{x} vs. {y}',**pair(x,y)) for x,y in fam]; h=holm([z['p'] for z in r])
    for z,hh in zip(r,h): z['holm']=float(hh)
    out[name]=r
# PID vs DRL: one-sample t of DRL seed averages against PID value
pid=float(avg[(avg.algo=='PID')&(avg.cond=='nominal')]['rmse3d'].iloc[0])
out['pid_vs']={a:dict(zip(['t','p'],map(float,stats.ttest_1samp(av[a],pid)))) for a in ALG}
out['seed_avg']={a:[float(x) for x in av[a].values] for a in ALG}
json.dump(out,open('results/numbers.json','w'),indent=0)  # every number quoted in the paper
f=lambda v,k=2: '–' if v[0] is None else (f'{v[0]:.{k}f} ± {v[1]:.{k}f}' if v[1] is not None else f'{v[0]:.{k}f}')
print('AVG nominal / param / wind (rmse3d, completion):')
for a in AP: print(a, *[f(out['avg'][a][c]['rmse3d']) for c in ['nominal','parametric','wind']], *[f(out['avg'][a][c]['completed']) for c in ['nominal','parametric','wind']])
print('other avg metrics nominal: psi, settling, maxdev, tv, coupling')
for a in AP: print(a,*[f(out['avg'][a]['nominal'][m]) for m in ['rmse_z','rmse_psi','settling','max_dev','control_tv','coupling']])
print('conv all',{a:f(out['conv'][a]['all'],1) for a in ALG}); print('train h',{a:f(out['train_h'][a]) for a in ALG}); print('lat',out['latency'])
for s in ['stats1','stats2']:
    for z in out[s]: print(z['cmp'],' '.join(f'{k}={v:.4f}' for k,v in z.items() if k!='cmp'))
print('pid_vs',{a:round(v['p'],4) for a,v in out['pid_vs'].items()}, 'PID',pid)
print('inc param avg',{a:f(out['inc_parametric'][a]['avg'],1) for a in AP}); print('inc wind avg',{a:f(out['inc_wind'][a]['avg'],1) for a in AP})
print('seed avgs',{a:[round(x,2) for x in v] for a,v in out['seed_avg'].items()})
