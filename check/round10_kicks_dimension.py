"""Round 10 (25 Dec 2026). THIS HEADER IS COMMITTED BEFORE THE FIRST RUN. Simulation of the paper's own flow; V = I, g = 1.
THE KICK TEST AGAINST DIMENSION.  Round 4 B1 was in d = 3: n = 4 free tokens and one pinned token per label, every free
token displaced by a random tangent vector of size a, integrated to t = 3000; "returned" = each label holds its own
four tokens within chord 0.05. Largest a of {0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2} with 5 of 5 seeds returned:
opposite labels 0.5, 0.8, 1.2, 1.2, 1.2 and labels at 2pi/3: 0.8 at all, for beta/beta_c = 1.05, 1.2, 1.5, 2, 3.
Here the same in d = 8, 32, 64 (same seeds, same rule for "returned").
 Rule: in each of d = 8, 32, 64, for both label angles and all five beta/beta_c, the largest surviving kick is not
   smaller than in d = 3.
 Reason written before the run: a kicked token stays at angle arctan(a) from its own pinned token whatever the
   dimension, so it sees its label as strongly as in d = 3; in a high dimension the random kicks of different tokens
   are nearly orthogonal, so they have almost no common component along the one direction that is critical.
   Expectation: the surviving kick grows or stays, and the ceiling of 0.8 at 2pi/3 seen in d = 3 may lift.
Usage: python3 round10_kicks_dimension.py 8 | 32 | 64"""
import numpy as np, json, sys, os
from scipy.integrate import solve_ivp
d=int(sys.argv[1]); n=4; kicks=(0.02,0.05,0.1,0.2,0.3,0.5,0.8,1.2)
sys.argv=['x','none']; exec(open('round4_growth.py').read().split("if PART in('all','1')")[0])
def unit(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
def Ftok(X,P,beta):
    A=np.vstack([X,P]); S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
    return M-(M*X).sum(1,keepdims=True)*X
ref={'opposite':[0.5,0.8,1.2,1.2,1.2],'2pi/3':[0.8]*5}; out={}
for name,th,bc in (('opposite',np.pi,0.5*np.log(9.0)),('2pi/3',2*np.pi/3,beta_c(2*np.pi/3,4.0,1.0,8.0,500))):
    P=np.zeros((2,d)); P[0,0]=1; P[1,0]=np.cos(th); P[1,1]=np.sin(th); own=np.r_[np.tile(P[0],(n,1)),np.tile(P[1],(n,1))]; res=[]
    for fac in (1.05,1.2,1.5,2.0,3.0):
        best=0.0
        for a in kicks:
            ok=True
            for seed in range(5):
                rg=np.random.default_rng(900+seed); K=rg.standard_normal((2*n,d)); K-=(K*own).sum(1,keepdims=True)*own; K=a*K/np.linalg.norm(K,axis=1,keepdims=True)
                so=solve_ivp(lambda t,y:Ftok(unit(y.reshape(-1,d)),P,fac*bc).ravel(),[0,3000.0],unit(own+K).ravel(),rtol=1e-8,atol=1e-10,method='LSODA'); X=unit(so.y[:,-1].reshape(-1,d))
                near=np.argmin(np.linalg.norm(X[:,None]-P[None],axis=2),axis=1)
                good=(near[:n]==0).all() and (near[n:]==1).all() and max(np.linalg.norm(X[:n]-X[:n].mean(0),axis=1).max(),np.linalg.norm(X[n:]-X[n:].mean(0),axis=1).max())<0.05
                if not good: ok=False; break
            if ok: best=a
            else: break
        res.append(best)
    out[name]=dict(largest_kick=res,d3=ref[name],met=bool(all(x>=y for x,y in zip(res,ref[name])))); print(d,name,res,out[name]['met'],flush=True)
fn='round10_kicks_dimension.json'; o=json.load(open(fn)) if os.path.exists(fn) else {}
o[str(d)]=out; json.dump(o,open(fn,'w'),indent=1)
