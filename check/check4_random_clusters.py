"""Seed check 4 (cluster-lifetime chat, 18 Dec 2026). REGISTERED BEFORE THE RUN.
Random k-cluster states on S^2 (d = 3), k in {3,4,5}, sizes uniform in 1..8, centres uniform with all
pairwise angles >= 0.3 rad, V = I, g = 1, beta in {6, 9}; 20 states per (k, beta), seed 418.
T_sim  = time, in the reduced flow of all k clusters, until the first pair is within chord 0.05.
T_pred = min over pairs of the exact two-cluster time of that pair ALONE (seed row 4 integral).
Registered expectation: ratio R = T_sim/T_pred
  beta = 9: R within [1/2, 2] in >= 90 % of states, median within [0.7, 1.4];
  beta = 6: R within [1/3, 3] in >= 80 % of states.
Also reported, no rule: whether the pair that merges is the predicted pair. Runs not merged by t = 1e8
are counted as outside. Verification of mathematics, not measurement."""
import numpy as np, json
from scipy.integrate import quad, solve_ivp
rng=np.random.default_rng(418); g=1.0; d=3; chord=0.05; th_end=2*np.arcsin(chord/2)
def pair_time(n1,n2,th0,beta):
    def rate(th):
        e=np.exp(-beta*(1-np.cos(th))); return g*np.sin(th)*(n2*e/(n1+n2*e)+n1*e/(n2+n1*e))
    return quad(lambda t:1/rate(t),th_end,th0,limit=300,epsrel=1e-9)[0]
def draw(k):
    while True:
        C=rng.standard_normal((k,d)); C/=np.linalg.norm(C,axis=1,keepdims=True)
        G=C@C.T; np.fill_diagonal(G,-1)
        if np.arccos(G.max())>=0.3: return C
def sim(C,n,beta):
    k=len(n)
    def rhs(t,y):
        X=y.reshape(k,d); X=X/np.linalg.norm(X,axis=1,keepdims=True)
        S=beta*X@X.T; W=n[None,:]*np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True)
        M=W@X; return (g*(M-(M*X).sum(1,keepdims=True)*X)).ravel()
    def ev(t,y):
        X=y.reshape(k,d); D=np.linalg.norm(X[:,None]-X[None],axis=2)+10*np.eye(k); return D.min()-chord
    ev.terminal=True
    s=solve_ivp(rhs,[0,1e8],C.ravel(),events=ev,rtol=1e-9,atol=1e-12,method='LSODA')
    if not len(s.t_events[0]): return None,None
    X=s.y_events[0][0].reshape(k,d); D=np.linalg.norm(X[:,None]-X[None],axis=2)+10*np.eye(k)
    return float(s.t_events[0][0]),tuple(sorted(np.unravel_index(D.argmin(),D.shape)))
rows=[]
for beta in (6.0,9.0):
    for k in (3,4,5):
        for _ in range(20):
            C=draw(k); n=rng.integers(1,9,k).astype(float)
            best=None
            for i in range(k):
                for j in range(i+1,k):
                    t=pair_time(n[i],n[j],np.arccos(np.clip(C[i]@C[j],-1,1)),beta)
                    if best is None or t<best[0]: best=(t,(i,j))
            T,pr=sim(C,n,beta)
            rows.append(dict(beta=beta,k=k,T_pred=best[0],T_sim=T,ratio=(T/best[0] if T else None),same_pair=(pr==best[1]) if T else None))
def summ(beta,lo,hi):
    r=[x for x in rows if x['beta']==beta]; R=np.array([x['ratio'] if x['ratio'] else np.inf for x in r])
    fin=R[np.isfinite(R)]
    return dict(beta=beta,states=len(r),not_merged=int((~np.isfinite(R)).sum()),frac_inside=float(((R>=lo)&(R<=hi)).mean()),
        median=float(np.median(fin)),min=float(fin.min()),max=float(fin.max()),q10=float(np.quantile(fin,.1)),q90=float(np.quantile(fin,.9)),
        same_pair_frac=float(np.mean([x['same_pair'] for x in r if x['same_pair'] is not None])))
s6=summ(6.0,1/3,3); s9=summ(9.0,1/2,2)
s6['met']=bool(s6['frac_inside']>=0.8); s9['met']=bool(s9['frac_inside']>=0.9 and 0.7<=s9['median']<=1.4)
json.dump(dict(rows=rows,summary=[s6,s9]),open('check4_random_clusters.json','w'),indent=1); print(s6); print(s9)
