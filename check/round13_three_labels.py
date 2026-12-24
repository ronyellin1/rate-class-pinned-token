"""Round 13 (25 Dec 2026). THIS HEADER IS COMMITTED BEFORE THE FIRST RUN. Simulation of the paper's own flow; V = I, g = 1.
THE RANDOM START WITH THREE LABELS.  Three pinned tokens at 120 degrees on a great circle (one per label, m = 1),
N = 24 free tokens uniform on the sphere in dimension d, 20 seeds, to t = 1e7 or until every token is within chord
0.05 of a pinned position. Counted per run: how many of the three labels hold tokens (3, 2 or 1), or UNSETTLED.
ASSUMPTIONS, stated: (a) at 120 degrees the three pinned tokens sum to zero, so they cancel in the tokens' average as
two opposite ones do, and the same route (one clump first, then capture) is open; (b) the m of the two-label law
(eq. power: beta* = 1.26 d^0.40 N^0.14 m^-0.71) is the number of pinned tokens per label; (c) how that law should
change with a third label is NOT known, so what is registered are two statements that can fail.
 d = 8:  beta = 3, 4, 5, 6, 7.5        d = 16: beta = 4, 5, 6, 7.5, 9        d = 32: beta = 5, 6.5, 8, 9.5, 11.5
 T2  the half-point of "at least two labels hold tokens" (linear interpolation of the count through 10 of 20) is
     within 25 % of the two-label law at the same (d, N, m): 4.52, 5.97, 7.89 for d = 8, 16, 32.
 T3  the half-point of "all three labels hold tokens", where it exists on the grid in at least two dimensions,
     has a dimension exponent within 0.40 +- 0.15.
 Stated before the run: I do not know whether the all-three half-point lies on these grids; if it does not, T3 is
 reported as not assessable, not as met.
Usage: python3 round13_three_labels.py 8 | 16 | 32"""
import numpy as np, json, sys, os
from scipy.integrate import solve_ivp
d=int(sys.argv[1]); N=24; betas={8:(3,4,5,6,7.5),16:(4,5,6,7.5,9),32:(5,6.5,8,9.5,11.5)}[d]
P=np.zeros((3,d)); 
for k in range(3): P[k,0]=np.cos(2*np.pi*k/3); P[k,1]=np.sin(2*np.pi*k/3)
def unit(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
def Ftok(X,beta):
    A=np.vstack([X,P]); S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
    return M-(M*X).sum(1,keepdims=True)*X
rows=[]
for beta in betas:
    cnt={'3':0,'2':0,'1':0,'UNSETTLED':0}; sp=[]; ts_=[]
    for seed in range(20):
        X0=unit(np.random.default_rng(2000+seed).standard_normal((N,d)))
        def ev(t,y):
            X=unit(y.reshape(-1,d)); return np.linalg.norm(X[:,None]-P[None],axis=2).min(1).max()-0.05
        ev.terminal=True; ev.direction=-1
        so=solve_ivp(lambda t,y:Ftok(unit(y.reshape(-1,d)),beta).ravel(),[0,1e7],X0.ravel(),events=ev,rtol=1e-8,atol=1e-10,method='LSODA'); X=unit(so.y[:,-1].reshape(-1,d))
        D=np.linalg.norm(X[:,None]-P[None],axis=2); k=[int((D[:,j]<0.0501).sum()) for j in range(3)]
        key=str(sum(1 for x in k if x>0)) if sum(k)==N else 'UNSETTLED'; cnt[key]+=1; sp.append(sorted(k,reverse=True)); ts_.append(float(so.t[-1]))
    rows.append(dict(beta=beta,counts=cnt,splits=sp,t_settle_median=float(np.median(ts_)))); print(d,beta,cnt,'%.3g'%np.median(ts_),flush=True)
def half(vals):
    for i in range(len(vals)-1):
        if vals[i]<10<=vals[i+1]: return float(betas[i]+(10-vals[i])/(vals[i+1]-vals[i])*(betas[i+1]-betas[i]))
    return None
h2=half([r['counts']['3']+r['counts']['2'] for r in rows]); h3=half([r['counts']['3'] for r in rows]); law=1.2562804716*d**0.40316*N**0.14058
fn='round13_three_labels.json'; o=json.load(open(fn)) if os.path.exists(fn) else {}
o[str(d)]=dict(d=d,rows=rows,half_at_least_two=h2,half_all_three=h3,two_label_law=float(law)); json.dump(o,open(fn,'w'),indent=1); print(d,'half>=2',h2,'half 3',h3,'law',round(law,2))
