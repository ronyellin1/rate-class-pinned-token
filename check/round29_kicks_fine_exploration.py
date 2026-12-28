"""Round 29 (28 Dec 2026). THIS HEADER IS COMMITTED BEFORE THE FIRST RUN.
EXPLORATION, DECLARED BEFOREHAND AS NOT FOR THE PAPER (Ron, 28 Dec: "it's more for us ... I'm treating it beforehand as
nothing for the paper"). It is kept in the repository like everything else.
Question left by round 28: near the threshold, does the kick from which the tokens return depend on the number of free
tokens n, on the ratio n/m, or on neither? Round 28 could not say: five seeds and a coarse list of kicks.
Here: d = 3, V = I, g = 1, the same test and the same rule for "returned" as rounds 4, 10 and 28, t = 3000, with
 kicks 0.20, 0.25, ..., 0.80 rad and twenty seeds (rng 1000 + seed; the same directions at every kick size),
 beta/beta_c = 1.05 and 1.2, opposite labels and labels at 2pi/3,
 counts (n, m): ratio fixed at 4: (4,1), (8,2), (16,4);  one pinned token: (4,1), (8,1), (16,1).
Measured: the number of the twenty seeds that return at each kick; a_half = the kick at which that number first falls
 below ten, read by a straight line between the two neighbouring kicks (0.80+ if it never does, <0.20 if below ten at 0.20).
Rule (a way to state the outcome, not a claim of the paper): in each of the four (angle, beta/beta_c) cells, a_half of
 every count lies within 20% of that of (4,1).  "Met" = the counts do not matter at this resolution.
What is expected, written before the run: Claude's reason in round 28 (larger n tolerates larger kicks, as sqrt(n)) was
 not borne out; Ron reads a dependence on the ratio n/m in round 28; the calculated edge of the collective tilt hardly
 depends on the ratio (0.223, 0.215, 0.210 rad at 1.05 beta_c for ratios 4, 8, 16).  Claude's expectation: no dependence
 beyond 20% on either n or the ratio.  A rule not met is a finding.
Usage: python3 round29_kicks_fine_exploration.py"""
import numpy as np, json, sys, time
from scipy.integrate import solve_ivp
sys.argv=['x','none']; exec(open('round4_growth.py').read().split("if PART in('all','1')")[0])
d=3; kicks=[round(0.20+0.05*i,2) for i in range(13)]; NS=20
def unit(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
def Ftok(X,P,beta):
    A=np.vstack([X,P]); S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
    return M-(M*X).sum(1,keepdims=True)*X
def ahalf(c):
    if c[0]<10: return '<0.20'
    for i in range(len(c)-1):
        if c[i]>=10>c[i+1]: return round(kicks[i]+(c[i]-10)/(c[i]-c[i+1])*0.05,3)
    return '0.80+'
out={}; t0=time.time()
for n,m in ((4,1),(8,2),(16,4),(8,1),(16,1)):
    r=n/m
    for name,th,bc in (('opposite',np.pi,0.5*np.log(1+2*r)),('2pi/3',2*np.pi/3,beta_c(2*np.pi/3,r,0.5,14.0,500))):
        p=np.zeros((2,d)); p[0,0]=1; p[1,0]=np.cos(th); p[1,1]=np.sin(th); P=np.repeat(p,m,axis=0); own=np.r_[np.tile(p[0],(n,1)),np.tile(p[1],(n,1))]
        for fac in (1.05,1.2):
            cnt=[]
            for a in kicks:
                k=0
                for seed in range(NS):
                    rg=np.random.default_rng(1000+seed); K=rg.standard_normal((2*n,d)); K-=(K*own).sum(1,keepdims=True)*own; K=a*K/np.linalg.norm(K,axis=1,keepdims=True)
                    so=solve_ivp(lambda t,y:Ftok(unit(y.reshape(-1,d)),P,fac*bc).ravel(),[0,3000.0],unit(own+K).ravel(),rtol=1e-8,atol=1e-10,method='LSODA'); X=unit(so.y[:,-1].reshape(-1,d))
                    near=np.argmin(np.linalg.norm(X[:,None]-p[None],axis=2),axis=1)
                    k+=bool((near[:n]==0).all() and (near[n:]==1).all() and max(np.linalg.norm(X[:n]-X[:n].mean(0),axis=1).max(),np.linalg.norm(X[n:]-X[n:].mean(0),axis=1).max())<0.05)
                cnt.append(k)
            out[f'{n},{m} {name} {fac}']=dict(beta_c=float(bc),returned_of_20=cnt,a_half=ahalf(cnt)); print(n,m,name,fac,cnt,ahalf(cnt),'%.0fs'%(time.time()-t0),flush=True)
            json.dump(dict(kicks=kicks,cases=out),open('round29_kicks_fine_exploration.json','w'),indent=1)
