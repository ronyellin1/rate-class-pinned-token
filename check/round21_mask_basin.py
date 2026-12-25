"""Round 21 (registered 25 Dec 2026, committed before any run).  THE BASIN UNDER THE CAUSAL MASK: ONE BOUNDED RUN.

Setting: as the dimension table of the paper (round 9): 24 free tokens uniform on the sphere, one pinned token at each
of two opposite points, V = I, gain 1, dimensions 3, 8, 32, beta = 1.2, 2, 3, 5 times beta_c (and 8 times in d = 32),
beta_c = 0.5 ln 25 (the threshold WITHOUT the mask, used only to set the same values of beta). 20 seeds per cell.
New: the causal mask. Token i attends to the two pinned tokens, to the free tokens with index <= i.
Without the mask (paper, Table dim) the runs keeping both labels were: d=3: 4, 14, 18, 20; d=8: 0, 3, 10, 20;
d=32: 0, 0, 1, 11, 17.

Reasoning written before the run. Without the mask all 24 tokens gather into one clump, which is then captured. Under
the mask an early token is pulled by few others: token 2 only by token 1 and the pinned tokens. So the early tokens
can separate toward their own labels where 24 tokens together cannot, and once two early tokens sit on different
labels the later ones are drawn to the nearer of two nuclei. Both labels should be kept more often, the outcome
should be decided by the early tokens, and a captured run should follow its first token.
REGISTERED.
 K1  in every cell the number of runs keeping both labels is at least the number without the mask minus 3.
 K2  at 3 beta_c in d = 32 at least 10 of 20 runs keep both labels (1 of 20 without the mask).
 K3  in at least 80 % of the runs that keep both labels (all cells pooled), both labels are already held within the
     first six tokens.
 K4  in at least 80 % of the captured runs (all cells pooled) the label that takes all tokens is the one nearer to
     the first token at the start.
END OF A RUN: every free token within chord 0.25 of a pinned token, then 200 more time units, each token assigned to
its nearer pinned token; not ended at t = 1e7: UNSETTLED. Seeds: default_rng(2100 + s), normalised normal vectors.
"""
import numpy as np, json, time, sys
from scipy.integrate import solve_ivp
from multiprocessing import Pool
N=24; BC=0.5*np.log(25.0); UNMASKED={3:[4,14,18,20],8:[0,3,10,20],32:[0,0,1,11,17]}
MASK=np.zeros((N,N+2),bool); MASK[:,:2]=True
for i in range(N): MASK[i,2:3+i]=True
def unit(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
def run(job):
    d,k,seed=job; beta=k*BC; P=np.zeros((2,d)); P[0,0]=1; P[1,0]=-1
    def F(X):
        A=np.vstack([P,X]); S=beta*X@A.T; S[~MASK]=-np.inf; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
        return M-(M*X).sum(1,keepdims=True)*X
    rhs=lambda t,y:F(unit(y.reshape(-1,d))).ravel()
    def ev(t,y):
        X=unit(y.reshape(-1,d)); return np.minimum(np.linalg.norm(X-P[0],axis=1),np.linalg.norm(X-P[1],axis=1)).max()-0.25
    ev.terminal=True; ev.direction=-1
    X0=unit(np.random.default_rng(2100+seed).standard_normal((N,d)))
    so=solve_ivp(rhs,[0,1e7],X0.ravel(),events=ev,rtol=1e-8,atol=1e-10,method='LSODA'); settled=len(so.t_events[0])>0; X=unit(so.y[:,-1].reshape(-1,d))
    if settled:
        X=unit(solve_ivp(rhs,[0,200.0],X.ravel(),rtol=1e-8,atol=1e-10,method='LSODA').y[:,-1].reshape(-1,d))
    lab=(X[:,0]<0).astype(int)      # 0: label +e1, 1: label -e1
    return dict(d=d,k=k,seed=seed,settled=bool(settled),t_end=float(so.t[-1]),labels=lab.tolist(),first_token_start_side=int(X0[0,0]<0),
                max_chord=float(np.minimum(np.linalg.norm(X-P[0],axis=1),np.linalg.norm(X-P[1],axis=1)).max()))
if __name__=='__main__':
    jobs=[(d,k,s) for d in (3,8,32) for k in ((1.2,2,3,5,8) if d==32 else (1.2,2,3,5)) for s in range(20)]
    jobs.sort(key=lambda j:-(j[0]*j[1])); t0=time.time(); res=[]
    with Pool(2) as pool:
        for i,r in enumerate(pool.imap_unordered(run,jobs),1):
            res.append(r)
            if i%20==0: print(i,len(jobs),'%.0f s'%(time.time()-t0),flush=True)
    out=dict(runs=res,cells={},seconds=time.time()-t0)
    kept_runs=[];cap_runs=[]
    for d in (3,8,32):
        ks=(1.2,2,3,5,8) if d==32 else (1.2,2,3,5); row=[]
        for k in ks:
            rr=[r for r in res if r['d']==d and r['k']==k]; kept=[r for r in rr if r['settled'] and 0<sum(r['labels'])<N]; cap=[r for r in rr if r['settled'] and sum(r['labels']) in (0,N)]
            kept_runs+=kept; cap_runs+=cap
            row.append(dict(k=k,kept=len(kept),captured=len(cap),unsettled=sum(1 for r in rr if not r['settled']),t_median=float(np.median([r['t_end'] for r in rr])),
                            minority=[min(sum(r['labels']),N-sum(r['labels'])) for r in kept]))
        out['cells'][d]=row; print(d,[(x['k'],x['kept'],x['captured'],x['unsettled'],'%.0f'%x['t_median']) for x in row])
    K1=all(x['kept']>=UNMASKED[d][i]-3 for d in (3,8,32) for i,x in enumerate(out['cells'][d]))
    K2=[x for x in out['cells'][32] if x['k']==3][0]['kept']>=10
    f3=np.mean([len(set(r['labels'][:6]))==2 for r in kept_runs]) if kept_runs else None
    f4=np.mean([(r['labels'][0]==r['first_token_start_side']) for r in cap_runs]) if cap_runs else None
    out['verdicts']=dict(K1=bool(K1),K2=bool(K2),K3_fraction=None if f3 is None else float(f3),K3=bool(f3 is not None and f3>=0.8),K4_fraction=None if f4 is None else float(f4),K4=bool(f4 is not None and f4>=0.8),n_kept=len(kept_runs),n_captured=len(cap_runs))
    print(out['verdicts']); json.dump(out,open('round21_mask_basin.json','w'),indent=1)
