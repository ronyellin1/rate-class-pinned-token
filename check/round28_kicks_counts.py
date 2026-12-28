"""Round 28 (28 Dec 2026). THIS HEADER IS COMMITTED BEFORE THE FIRST RUN. Simulation of the paper's own flow; V = I, g = 1.
THE KICK TEST AGAINST THE COUNTS.  Rounds 4 and 10 ran it for n = 4 free tokens and m = 1 pinned token per label only.
Ron's question (28 Dec): why was it not tried with more free tokens.  Here: d = 3, the same test, the same seeds, the
same kicks {0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2} rad, the same end time t = 3000, the same rule for "returned"
(each label holds its own n tokens within chord 0.05), for (n, m) = (8, 1), (16, 1) and (8, 2), opposite labels and
labels at 2pi/3, beta/beta_c = 1.05, 1.2, 1.5, 2, 3 with beta_c that of the counts run.
 Reference (n, m) = (4, 1), d = 3: opposite 0.5, 0.8, 1.2, 1.2, 1.2; 2pi/3: 0.8 at all five.
 Rule: for each of the three counts, both label angles and all five beta/beta_c, the largest kick from which all five
   seeds return is not smaller than the reference value.
 Reason written before the run: the kicks of different tokens are independent, so their common component along the one
   critical direction (all tokens of a cluster tilting together) is about a/sqrt(n) and falls as n grows; and a kicked
   token is at the same angle from its own pinned token whatever n is.  Against it: with more free tokens per pinned
   token the scattered cluster is a larger part of what each token sees, and at 1.05 beta_c the margin is small.
   Expectation: met for (8, 2), which has the ratio n/m of the reference; for (8, 1) and (16, 1) met away from the
   threshold, and the value at 1.05 beta_c is the one that could fall.
 A rule not met is reported as found.
Usage: python3 round28_kicks_counts.py n m"""
import numpy as np, json, sys, os, time
from scipy.integrate import solve_ivp
n=int(sys.argv[1]); m=int(sys.argv[2]); d=3; kicks=(0.02,0.05,0.1,0.2,0.3,0.5,0.8,1.2)
sys.argv=['x','none']; exec(open('round4_growth.py').read().split("if PART in('all','1')")[0])
def unit(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
def Ftok(X,P,beta):
    A=np.vstack([X,P]); S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
    return M-(M*X).sum(1,keepdims=True)*X
ref={'opposite':[0.5,0.8,1.2,1.2,1.2],'2pi/3':[0.8]*5}; out={}; t0=time.time()
r=n/m
for name,th,bc in (('opposite',np.pi,0.5*np.log(1+2*r)),('2pi/3',2*np.pi/3,beta_c(2*np.pi/3,r,0.5,14.0,500))):
    p=np.zeros((2,d)); p[0,0]=1; p[1,0]=np.cos(th); p[1,1]=np.sin(th); P=np.repeat(p,m,axis=0)
    own=np.r_[np.tile(p[0],(n,1)),np.tile(p[1],(n,1))]; res=[]
    for fac in (1.05,1.2,1.5,2.0,3.0):
        best=0.0
        for a in kicks:
            ok=True
            for seed in range(5):
                rg=np.random.default_rng(900+seed); K=rg.standard_normal((2*n,d)); K-=(K*own).sum(1,keepdims=True)*own; K=a*K/np.linalg.norm(K,axis=1,keepdims=True)
                so=solve_ivp(lambda t,y:Ftok(unit(y.reshape(-1,d)),P,fac*bc).ravel(),[0,3000.0],unit(own+K).ravel(),rtol=1e-8,atol=1e-10,method='LSODA'); X=unit(so.y[:,-1].reshape(-1,d))
                near=np.argmin(np.linalg.norm(X[:,None]-p[None],axis=2),axis=1)
                good=(near[:n]==0).all() and (near[n:]==1).all() and max(np.linalg.norm(X[:n]-X[:n].mean(0),axis=1).max(),np.linalg.norm(X[n:]-X[n:].mean(0),axis=1).max())<0.05
                if not good: ok=False; break
            if ok: best=a
            else: break
        res.append(best)
    out[name]=dict(beta_c=float(bc),largest_kick=res,reference_n4_m1=ref[name],met=bool(all(x>=y for x,y in zip(res,ref[name])))); print(n,m,name,'beta_c %.4f'%bc,res,out[name]['met'],'%.0fs'%(time.time()-t0),flush=True)
fn='round28_kicks_counts.json'; o=json.load(open(fn)) if os.path.exists(fn) else {}
o[f'{n},{m}']=out; json.dump(o,open(fn,'w'),indent=1)
