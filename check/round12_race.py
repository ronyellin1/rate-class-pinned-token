"""Round 12 (25 Dec 2026). THIS HEADER IS COMMITTED BEFORE THE FIRST RUN.  SECOND ATTEMPT at the random start, as a race
in time (Ron: the labels pull from the first instant). Same setting as round 11.

DERIVATION (early times, inner products between different tokens small). With a_i = x_i.e, abar their mean, and
 Z = e^beta + (N-1) e^{beta^2/(2d)} + 2m  (self, the other tokens, the pinned tokens):
   d a_i / dt = (N/Z) abar + ((2 m beta - 1)/Z) a_i .
 (The -1: the pull of the others on token i is toward their mean without i.)  Hence
   gathering:    the mean of the tokens, in whatever direction it points, grows at  r_c = (N-1)/Z ;
   separation:   a_i - abar, the spread of the tokens ALONG THE LABEL AXIS, grows at  r_s = (2 m beta - 1)/Z .
 Both act from t = 0. Z cancels in their ratio.
 The clump is formed when the mean, of size ~ 1/sqrt(N) at the start, reaches order one: t_c ~ ln(sqrt(N)) / r_c.
 The spread along the axis starts at ~ 1/sqrt(d). Both labels are kept if it has reached order one by t_c:
   (1/sqrt(d)) exp(r_s t_c) > c    <=>    beta > beta* = [ 1 + (N-1) ln(c^2 d) / ln N ] / (2m).
 So beta* grows like ln d (not sqrt d), like N/ln N, and like 1/m.
 ONE constant, c, fitted on the three m = 1 half-points already measured in the regime of the derivation
 (d = 16, 32, 64, N = 24: 6.0, 7.9, 10.7): ln c^2 = -1.339 (c = 0.51). Seen before this registration and therefore
 not tests: those three, and at (64,24,4) the counts 12/20 at beta = 4 and 20/20 at 5.5.
 The low dimensions (d = 3, 8), where beta > sqrt(d) throughout, are outside the derivation and not claimed.

REGISTERED
 R2 the separation rate on two fresh cases, at t = 0, 20 seeds pooled: regression slope of d a_i/dt on a_i (per-seed
    intercept) within 10 % of (2 m beta - 1)/Z, for (d,N,m,beta) = (64,24,4,2) and (32,12,1,4).
 Y  four new half-points (20 seeds per beta, to t = 1e7 or settled; half-point by linear interpolation):
      Y1 (64,24,2)  beta = 3.5, 4.5, 5.5, 6.5, 8      prediction 5.35
      Y2 (64,24,4)  beta = 1.5, 2, 2.7, 3.3, 4        prediction 2.68   (the earlier 12/20 at beta = 4 says this
                                                      one may come out high; stated before the run)
      Y3 (64,12,1)  beta = 4.5, 5.5, 6.7, 8, 9.5      prediction 6.74
      Y4 (16,12,1)  beta = 2.2, 3, 3.7, 4.5, 5.5      prediction 3.67
    Pass: each half-point within 20 % of its prediction. Reported one by one; a failure is reported as such.
Usage: python3 round12_race.py R2 | Y1 | Y2 | Y3 | Y4"""
import numpy as np, json, sys, os
from scipy.integrate import solve_ivp
PART=sys.argv[1]; fn='round12_race.json'; LC2=-1.339
def save(k,v):
    o=json.load(open(fn)) if os.path.exists(fn) else {}; o[k]=v; json.dump(o,open(fn,'w'),indent=1)
def unit(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
def mk(d,m):
    P=np.zeros((2*m,d)); P[:m,0]=1; P[m:,0]=-1; return P
def Ftok(X,P,beta):
    A=np.vstack([X,P]); S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
    return M-(M*X).sum(1,keepdims=True)*X
def bstar(d,N,m): return (1+(N-1)*(np.log(d)+LC2)/np.log(N))/(2*m)
if PART=='R2':
    res=[]
    for d,N,m,beta in ((64,24,4,2.0),(32,12,1,4.0)):
        P=mk(d,m); Z=np.exp(beta)+(N-1)*np.exp(beta**2/(2*d))+2*m; num=den=0.0
        for seed in range(20):
            X=unit(np.random.default_rng(2000+seed).standard_normal((N,d))); F=Ftok(X,P,beta); a=X[:,0]; ad=F[:,0]
            num+=((a-a.mean())*(ad-ad.mean())).sum(); den+=((a-a.mean())**2).sum()
        s=num/den; pr=(2*m*beta-1)/Z; res.append(dict(d=d,N=N,m=m,beta=beta,slope=float(s),pred=float(pr),ok=bool(abs(s/pr-1)<=0.10)))
    save('R2',dict(rows=res,met=bool(all(r['ok'] for r in res)))); print(res)
if PART in('Y1','Y2','Y3','Y4'):
    d,N,m,betas={'Y1':(64,24,2,(3.5,4.5,5.5,6.5,8)),'Y2':(64,24,4,(1.5,2,2.7,3.3,4)),'Y3':(64,12,1,(4.5,5.5,6.7,8,9.5)),'Y4':(16,12,1,(2.2,3,3.7,4.5,5.5))}[PART]; P=mk(d,m); pred=float(bstar(d,N,m)); rows=[]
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
    save(PART,dict(d=d,N=N,m=m,rows=rows,half_point=half,prediction=pred,met=bool(half is not None and abs(half/pred-1)<=0.20))); print(PART,'half',half,'pred',round(pred,2))
