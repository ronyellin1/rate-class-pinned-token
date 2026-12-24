"""Round 9 (24 Dec 2026). THIS HEADER IS COMMITTED BEFORE THE FIRST RUN. Simulation of the paper's own flow; V = I, g = 1.
THE BASIN AGAINST DIMENSION.  Round 8 found that from random starts the label-keeping state is reached later in
d = 8 than in d = 3 (24 free tokens, one pinned token at each of two opposite points; beta_c = (1/2) ln 25).
Here d = 32 and d = 64, same counts, 20 seeds (the same seed numbers), to t = 1e4, at
beta/beta_c = 1.2, 2, 3, 5, 8, 12.  Outcomes KEEP / CAPTURED / OTHER as before.
 P (rule): at each beta/beta_c in {1.2, 2, 3, 5} the number of KEEP runs does not rise from d = 8 (0, 3, 10, 20) to
   d = 32 to d = 64, with a tolerance of 2 runs.
 E (expectation, with its reason, to be tested): a random token in dimension d has inner product of order 1/sqrt(d)
   with a pinned token, so it tells the two labels apart only when beta/sqrt(d) is of order one; until then the
   free tokens attract each other, form one cluster, and that cluster is captured. So the beta at which half the
   runs are kept should grow like sqrt(d): about 2.6 (d = 3), 4.8 (d = 8) from rounds 4 and 8, hence about 10
   (d = 32) and 14 (d = 64), i.e. first reaching half at beta/beta_c = 5 or 8 for d = 32 and 8 or 12 for d = 64.
   Stated before the run. OTHER outcomes may appear at the largest beta, where distant clusters merge slowly.
Usage: python3 round9_dimension.py 32 | 64"""
import numpy as np, json, sys, os
from scipy.integrate import solve_ivp
d=int(sys.argv[1]); Nf,m=24,1; bc=0.5*np.log(1+Nf/m); P=np.zeros((2,d)); P[0,0]=1; P[1,0]=-1
def unit(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
def Ftok(X,beta):
    A=np.vstack([X,P]); S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
    return M-(M*X).sum(1,keepdims=True)*X
rows=[]
for fac in (1.2,2.0,3.0,5.0,8.0,12.0):
    cnt={'KEEP':0,'CAPTURED':0,'OTHER':0}; sp=[]
    for seed in range(20):
        rg=np.random.default_rng(2000+seed); X0=unit(rg.standard_normal((Nf,d)))
        so=solve_ivp(lambda t,y:Ftok(unit(y.reshape(-1,d)),fac*bc).ravel(),[0,1e4],X0.ravel(),rtol=1e-8,atol=1e-10,method='LSODA'); X=unit(so.y[:,-1].reshape(-1,d))
        k0=int((np.linalg.norm(X-P[0],axis=1)<0.05).sum()); k1=int((np.linalg.norm(X-P[1],axis=1)<0.05).sum())
        if k0+k1==Nf and k0>0 and k1>0: cnt['KEEP']+=1
        elif k0==Nf or k1==Nf: cnt['CAPTURED']+=1
        else: cnt['OTHER']+=1
        sp.append([k0,k1])
    rows.append(dict(beta_over_beta_c=fac,beta=fac*bc,counts=cnt,tokens_on_pins=sp)); print(d,fac,cnt,flush=True)
fn='round9_dimension.json'; out=json.load(open(fn)) if os.path.exists(fn) else {}
out[str(d)]=dict(d=d,beta_c=float(bc),rows=rows); json.dump(out,open(fn,'w'),indent=1)
