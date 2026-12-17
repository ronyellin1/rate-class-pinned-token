"""Staircase with and without pins, several seeds, d = 3 (seed section 7 item 4; 18 Dec 2026).
REGISTERED BEFORE THE RUN. 24 free tokens uniform on S^2, V = I, g = 1, seeds 0..4, integrated to t = 1e4.
 arm A  no pins, beta = 6.
 arm B  three pins at 120 deg on a great circle, beta = 6 (above the three-label threshold for any split).
 arm C  the same pins, beta = 1.5 (below it).
 S1 (arm B): at t = 1e4 every free token is within chord 0.05 of a pin, and at least two pins hold tokens,
    in 5/5 seeds.
 S2 (arm C): at t = 1e4 all free tokens are in one cluster within chord 0.05 of ONE pin, in 5/5 seeds.
 S3 (arm A): the cluster count is non-increasing in time and below 24 at t = 1e4, in 5/5 seeds (no rule
    on the final number).
Cluster count: single linkage at chord 0.05 among free tokens. Verification, not measurement."""
import numpy as np, json
from scipy.integrate import solve_ivp
from scipy.cluster.hierarchy import fcluster, linkage
d=3; nf=24; ts=np.r_[0,np.logspace(-1,4,61)]
pins=np.array([[np.cos(a),np.sin(a),0] for a in (0,2*np.pi/3,4*np.pi/3)])
def run(seed,beta,P):
    rng=np.random.default_rng(seed); X0=rng.standard_normal((nf,d)); X0/=np.linalg.norm(X0,axis=1,keepdims=True)
    def rhs(t,y):
        X=y.reshape(nf,d); X=X/np.linalg.norm(X,axis=1,keepdims=True); A=np.vstack([X,P]) if len(P) else X
        S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
        return (M-(M*X).sum(1,keepdims=True)*X).ravel()
    s=solve_ivp(rhs,[0,ts[-1]],X0.ravel(),t_eval=ts,rtol=1e-8,atol=1e-11,method='LSODA')
    counts=[]
    for c in s.y.T:
        X=c.reshape(nf,d); X/=np.linalg.norm(X,axis=1,keepdims=True)
        counts.append(int(fcluster(linkage(X,'single'),0.05,'distance').max()))
    X=s.y[:,-1].reshape(nf,d); X/=np.linalg.norm(X,axis=1,keepdims=True)
    res=dict(seed=seed,beta=beta,pins=len(P),counts=counts,final_clusters=counts[-1])
    if len(P):
        D=np.linalg.norm(X[:,None]-P[None],axis=2); res['max_dist_to_nearest_pin']=float(D.min(1).max())
        res['tokens_per_pin']=[int((D.argmin(1)==j).sum()) for j in range(len(P))]
    return res
out=dict(times=ts.tolist(),A=[run(s,6.0,np.zeros((0,d))) for s in range(5)],B=[run(s,6.0,pins) for s in range(5)],C=[run(s,1.5,pins) for s in range(5)])
S1=all(r['max_dist_to_nearest_pin']<0.05 and sum(c>0 for c in r['tokens_per_pin'])>=2 for r in out['B'])
S2=all(r['max_dist_to_nearest_pin']<0.05 and r['final_clusters']==1 for r in out['C'])
S3=all(all(a>=b for a,b in zip(r['counts'],r['counts'][1:])) and r['final_clusters']<24 for r in out['A'])
out['summary']=dict(S1=bool(S1),S2=bool(S2),S3=bool(S3))
json.dump(out,open('staircase_pins_seeds.json','w'))
print(out['summary'])
for arm in 'ABC':
    for r in out[arm]: print(arm,r['seed'],'final',r['final_clusters'],r.get('tokens_per_pin'),round(r.get('max_dist_to_nearest_pin',0),4),'counts@t=1,10,100,1e3:',[r['counts'][np.searchsorted(ts,t)] for t in (1,10,100,1000)])
