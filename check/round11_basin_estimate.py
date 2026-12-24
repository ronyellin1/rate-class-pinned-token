"""Round 11 (25 Dec 2026). THIS HEADER IS COMMITTED BEFORE THE FIRST RUN.  ONE BOUNDED ATTEMPT at an estimate for the
random start (two opposite pinned positions +-e, m pinned tokens each, N free tokens uniform on the sphere in
dimension d, V = I, g = 1).  It is a scaling estimate with one fitted constant, not a theory.  If it fails the
table of the paper stays descriptive.

THE PICTURE.  Early on, inner products between different tokens are of order 1/sqrt(d), so attention is nearly uniform
over the others, plus the token itself (weight e^beta) and the pinned tokens (m e^{+-beta a}, a = x.e).
  Z ~ e^beta + N - 1 + 2m.
 (1) The free tokens pull on each other: their mean M = (1/N) sum x_i grows as dM/dt = (N/Z)(1 - 1/d) M, in whatever
     direction M happens to point (|M| ~ 1/sqrt(N) at the start). The two pinned groups cancel in this.
 (2) Each token is pulled to the label on its own side: da_i/dt = (N/Z) M.e + (2 m beta / Z) a_i for small beta a.
 (3) Once the clump has formed, a token still at a right angle to it gives it attention weight N and its own-side
     label m e^{beta |a|}. It goes to its label instead of the clump if beta |a| > ln(N/m), with |a| ~ 1/sqrt(d) times
     an order-one factor. So half the runs keep both labels near
          beta* = kappa sqrt(d) ln(N/m).
 kappa is fitted on the six configurations already run (half-points by linear interpolation of the kept counts):
   (d,N,m): (3,24,1) 2.9  (8,24,1) 4.83  (32,24,1) 7.9  (64,24,1) 10.7  (3,48,1) 3.3  (3,24,2) 1.95
   kappa = 0.527, 0.537, 0.439, 0.421, 0.492, 0.453; mean 0.48. It drifts down with d, which the estimate does not
   explain; that is stated here before the test.

REGISTERED
 R  rates at t = 0 (no integration; d = 64, N = 24, m = 1, beta = 3, 20 seeds pooled): the regression slope of
    da_i/dt on a_i (per-seed intercept) within 15 % of 2 m beta / Z; and (dM/dt . M)/|M|^2, averaged, within 15 % of
    (N/Z)(1 - 1/d).
 M  the mechanism, in the 20 runs at d = 64, beta = 3 beta_c(N=24,m=1) (all captured in round 9): in at least 16 of
    20 the free tokens form one clump (largest pairwise chord below 0.3) before any token is within chord 0.3 of a
    pinned position, and when it forms the clump is more than 30 degrees from the nearer pinned position.
 X  two new configurations, each at five values of beta, 20 seeds, to t = 1e7 or until every token is within chord
    0.05 of a pinned position:
      X1 (d,N,m) = (64,24,4), beta = 4, 5.5, 7, 8.5, 10.5      prediction beta* = 0.48 * 8 * ln 6   = 6.88
      X2 (d,N,m) = (16,24,1), beta = 3.5, 5, 6, 7, 8.5         prediction beta* = 0.48 * 4 * ln 24  = 6.10
    Pass: the half-point of the kept count (linear interpolation between grid values) within 20 % of the prediction,
    for both.  If the kept count never crosses 10 on the grid the rule is NOT MET for that configuration.
Usage: python3 round11_basin_estimate.py R | M | X1 | X2"""
import numpy as np, json, sys, os
from scipy.integrate import solve_ivp
PART=sys.argv[1]; fn='round11_basin_estimate.json'
def save(k,v):
    o=json.load(open(fn)) if os.path.exists(fn) else {}; o[k]=v; json.dump(o,open(fn,'w'),indent=1)
def unit(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
def mk(d,m):
    P=np.zeros((2*m,d)); P[:m,0]=1; P[m:,0]=-1; return P
def Ftok(X,P,beta):
    A=np.vstack([X,P]); S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
    return M-(M*X).sum(1,keepdims=True)*X
if PART=='R':
    d,N,m,beta=64,24,1,3.0; P=mk(d,m); Z=np.exp(beta)+N-1+2*m; num=den=0.0; mr=[]
    for seed in range(20):
        X=unit(np.random.default_rng(2000+seed).standard_normal((N,d))); F=Ftok(X,P,beta); a=X[:,0]; ad=F[:,0]
        num+=((a-a.mean())*(ad-ad.mean())).sum(); den+=((a-a.mean())**2).sum(); M=X.mean(0); mr.append(float(F.mean(0)@M/(M@M)))
    slope=num/den; r=dict(slope=float(slope),pred_slope=float(2*m*beta/Z),M_rate=float(np.mean(mr)),pred_M_rate=float(N/Z*(1-1/d)))
    r['met']=bool(abs(r['slope']/r['pred_slope']-1)<=0.15 and abs(r['M_rate']/r['pred_M_rate']-1)<=0.15); save('R',r); print(r)
if PART=='M':
    d,N,m=64,24,1; P=mk(d,m); beta=3*0.5*np.log(1+N/m); ts=np.logspace(-1,4,600); rows=[]
    for seed in range(20):
        X0=unit(np.random.default_rng(2000+seed).standard_normal((N,d)))
        so=solve_ivp(lambda t,y:Ftok(unit(y.reshape(-1,d)),P,beta).ravel(),[0,1e4],X0.ravel(),t_eval=ts,rtol=1e-8,atol=1e-10,method='LSODA')
        tc=tp=None; ang=None
        for k in range(len(so.t)):
            X=unit(so.y[:,k].reshape(-1,d)); G=X@X.T; maxch=np.sqrt(np.maximum(0,2-2*G.min()))
            dp=min(np.linalg.norm(X-P[0],axis=1).min(),np.linalg.norm(X-P[-1],axis=1).min())
            if tc is None and maxch<0.3: tc=float(so.t[k]); c=unit(X.mean(0)[None])[0]; ang=float(np.degrees(np.arccos(min(1,abs(c[0])))))
            if tp is None and dp<0.3: tp=float(so.t[k])
            if tc is not None and tp is not None: break
        rows.append(dict(seed=seed,t_clump=tc,t_first_token_at_pin=tp,clump_angle_from_nearer_pin_deg=ang,ok=bool(tc is not None and (tp is None or tc<tp) and ang is not None and ang>30)))
        print(seed,tc,tp,ang,flush=True)
    save('M',dict(beta=float(beta),rows=rows,n_ok=int(sum(r['ok'] for r in rows)),met=bool(sum(r['ok'] for r in rows)>=16))); print('M',sum(r['ok'] for r in rows))
if PART in('X1','X2'):
    d,N,m,betas,pred={'X1':(64,24,4,(4,5.5,7,8.5,10.5),0.48*8*np.log(6)),'X2':(16,24,1,(3.5,5,6,7,8.5),0.48*4*np.log(24))}[PART]; P=mk(d,m); rows=[]
    for beta in betas:
        cnt={'KEEP':0,'CAPTURED':0,'OTHER':0}; ts_=[]
        for seed in range(20):
            X0=unit(np.random.default_rng(2000+seed).standard_normal((N,d)))
            def ev(t,y):
                X=unit(y.reshape(-1,d)); return np.minimum(np.linalg.norm(X-P[0],axis=1),np.linalg.norm(X-P[-1],axis=1)).max()-0.05
            ev.terminal=True; ev.direction=-1
            so=solve_ivp(lambda t,y:Ftok(unit(y.reshape(-1,d)),P,beta).ravel(),[0,1e7],X0.ravel(),events=ev,rtol=1e-8,atol=1e-10,method='LSODA'); X=unit(so.y[:,-1].reshape(-1,d))
            k0=int((np.linalg.norm(X-P[0],axis=1)<0.0501).sum()); k1=int((np.linalg.norm(X-P[-1],axis=1)<0.0501).sum())
            o='KEEP' if (k0+k1==N and k0>0 and k1>0) else ('CAPTURED' if (k0==N or k1==N) else 'OTHER'); cnt[o]+=1; ts_.append(float(so.t[-1]))
        rows.append(dict(beta=beta,counts=cnt,t_settle_median=float(np.median(ts_)))); print(PART,beta,cnt,'%.3g'%np.median(ts_),flush=True)
    k=[r['counts']['KEEP'] for r in rows]; half=None
    for i in range(len(k)-1):
        if k[i]<10<=k[i+1]: half=float(betas[i]+(10-k[i])/(k[i+1]-k[i])*(betas[i+1]-betas[i])); break
    save(PART,dict(d=d,N=N,m=m,rows=rows,half_point=half,prediction=float(pred),met=bool(half is not None and abs(half/pred-1)<=0.20))); print(PART,'half',half,'pred',pred)
