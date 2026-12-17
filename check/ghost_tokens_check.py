"""Ghost check with individual tokens, d = 3 (cluster-lifetime chat, 18 Dec 2026).
REGISTERED BEFORE THE RUN: two pinned labels at angle 2pi/3 in R^3, m = 1 each, n free tokens started
within 1e-6 (random, all directions) of each pin, V = I, full token flow (no cluster or symmetry imposed).
 Q1  0.1 % below beta_c (beta_c from ghost_scaling_check.json): time for the mean of group 1 to reach
     0.9*theta/2 from its pin equals the reduced-flow integral within 2 %.
 Q2  1 % above beta_c: after 10x that time every free token is still within theta/4 of its own pin.
Verification of mathematics, not a measurement."""
import numpy as np, json
from scipy.integrate import solve_ivp
ref={(r['theta'],r['n']):r for r in json.load(open('ghost_scaling_check.json')) if r['case']=='angle'}
rng=np.random.default_rng(1812); th=2*np.pi/3; d=3; out=[]
pinA=np.array([1.,0,0]); pinB=np.array([np.cos(th),np.sin(th),0])
def run(n,beta,tmax,stop):
    X0=[]
    for p in (pinA,pinB):
        for _ in range(n):
            v=p+1e-6*rng.standard_normal(d); X0.append(v/np.linalg.norm(v))
    X0=np.array(X0); pins=np.array([pinA,pinB])
    def rhs(t,y):
        X=y.reshape(-1,d); X=X/np.linalg.norm(X,axis=1,keepdims=True); A=np.vstack([X,pins])
        S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True)
        M=W@A; F=M-(M*X).sum(1,keepdims=True)*X; return F.ravel()
    def ang1(y):
        X=y.reshape(-1,d); c=X[:n].mean(0); c/=np.linalg.norm(c); return np.arccos(np.clip(c@pinA,-1,1))
    ev=lambda t,y: ang1(y)-0.9*th/2; ev.terminal=True
    s=solve_ivp(rhs,[0,tmax],X0.ravel(),events=ev if stop else None,rtol=1e-9,atol=1e-12,method='LSODA')
    X=s.y[:,-1].reshape(-1,d); X/=np.linalg.norm(X,axis=1,keepdims=True)
    own=np.r_[np.tile(pinA,(n,1)),np.tile(pinB,(n,1))]
    return (float(s.t_events[0][0]) if stop and len(s.t_events[0]) else None), float(np.arccos(np.clip((X*own).sum(1),-1,1)).max())
for n in (4,15):
    r=ref[("2pi/3",n)]; bc=r['beta_c']; Tint=r['T_int_rel1em3']
    T,_=run(n,bc*(1-1e-3),20*Tint,True); _,dev=run(n,bc*1.01,10*Tint,False)
    out.append(dict(n=n,beta_c=bc,T_reduced=Tint,T_tokens=T,rel_diff=(abs(T-Tint)/Tint if T else None),
        Q1=bool(T is not None and abs(T-Tint)/Tint<=0.02),max_angle_from_own_pin_above=dev,Q2=bool(dev<th/4)))
json.dump(out,open('ghost_tokens_check.json','w'),indent=1)
for r in out: print(r)
