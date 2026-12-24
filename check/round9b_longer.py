"""Round 9b (24 Dec 2026). ADDENDUM, COMMITTED BEFORE ITS RUN, written after seeing round 9: at 8 and 12 beta_c
almost all runs were unsettled at t = 1e4 (tokens still away from both pinned positions), so expectation E could
not be assessed for d = 64. Same configuration and seeds, beta = 8 beta_c only, continued to t = 1e7.
No rule. Expectation carried over unchanged from round 9: at least half of the runs KEEP at 8 beta_c for d = 32
and for d = 64. Also recorded: the time at which each run first has every token within chord 0.05 of a pinned
position (its settling time), to say what depth a random start needs.
Usage: python3 round9b_longer.py 32 | 64"""
import numpy as np, json, sys, os
from scipy.integrate import solve_ivp
d=int(sys.argv[1]); Nf,m=24,1; bc=0.5*np.log(1+Nf/m); beta=8*bc; P=np.zeros((2,d)); P[0,0]=1; P[1,0]=-1
def unit(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
def Ftok(X):
    A=np.vstack([X,P]); S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
    return M-(M*X).sum(1,keepdims=True)*X
cnt={'KEEP':0,'CAPTURED':0,'OTHER':0}; rows=[]
for seed in range(20):
    rg=np.random.default_rng(2000+seed); X0=unit(rg.standard_normal((Nf,d)))
    def ev(t,y):
        X=unit(y.reshape(-1,d)); return np.minimum(np.linalg.norm(X-P[0],axis=1),np.linalg.norm(X-P[1],axis=1)).max()-0.05
    ev.terminal=True; ev.direction=-1
    so=solve_ivp(lambda t,y:Ftok(unit(y.reshape(-1,d))).ravel(),[0,1e7],X0.ravel(),events=ev,rtol=1e-8,atol=1e-10,method='LSODA'); X=unit(so.y[:,-1].reshape(-1,d))
    k0=int((np.linalg.norm(X-P[0],axis=1)<0.0501).sum()); k1=int((np.linalg.norm(X-P[1],axis=1)<0.0501).sum())
    o='KEEP' if (k0+k1==Nf and k0>0 and k1>0) else ('CAPTURED' if (k0==Nf or k1==Nf) else 'OTHER'); cnt[o]+=1
    rows.append(dict(seed=seed,outcome=o,split=[k0,k1],t_settle=float(so.t[-1]))); print(d,seed,o,[k0,k1],'%.3g'%so.t[-1],flush=True)
fn='round9b_longer.json'; out=json.load(open(fn)) if os.path.exists(fn) else {}
out[str(d)]=dict(d=d,beta=float(beta),counts=cnt,runs=rows); json.dump(out,open(fn,'w'),indent=1); print(d,cnt)
