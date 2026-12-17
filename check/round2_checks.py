"""Round 2 checks (cluster-lifetime chat, 18 Dec 2026): judge findings 6, 7, 8, 10; seed checks 2 and 5';
two limits assessed. THIS HEADER IS COMMITTED TO GIT BEFORE THE FIRST RUN. All: verification of mathematics
(simulation or finite differences against formulas of the same equation), not measurement.

R1 simplex, V = I: finite-difference reduced Jacobian against the table of section 5.2, k = 3..8,
   beta = 0.7, 2.5, d = k+1. Pass: largest eigenvalue difference <= 1e-8.
R2 opposite labels above beta_c (n = 4, 15; m = 1): the unstable point of the symmetric reduced field at
   beta/beta_c = 1.0001, 1.001, 1.01, 1.05, 1.5, 2.5, and the cubic coefficient c3 = f(phi)/phi^3 at beta_c
   (phi = 1e-2). Expectation: c3 > 0 (subcritical) and edge^2/(beta/beta_c - 1) equal within 20 % over the
   first three ratios (the edge closes on the node as a square root).
R3 capture below beta_c, opposite labels, individual tokens in d = 3 started within 1e-3 of their poles,
   (n, m, beta/beta_c) = (4,1,0.9), (15,1,0.97), (4,2,0.8), (8,1,0.5), (15,3,0.9), to t = 1e6 at most.
   Expectation: in 5/5 every free token ends within chord 0.05 of ONE pole.
R4 ghost with individual tokens, d = 3, theta = pi/2, n = 4, 15, m = 1, 0.1 % below beta_c: passage time
   (mean of group 1 reaches 0.9*theta/2) equals the reduced integral within 2 %.
R5 seed check 2, registered rerun: ambient finite-difference Jacobian at the two-pole state with unequal
   sizes and diagonal V against the eigenvalue list of Altafini's Lemma 10 (arXiv v1), 8 cases with a
   simple top eigenvalue on the axis or off it, and 4 cases at V = I (outside his Assumption 1).
   Pass: largest sorted difference <= 1e-7 in every case.
R6 seed check 5' (replaces check 5, whose eigenvalue form does not apply to plateaus that are not at
   rest): token runs as in paper 1 (n = 32, d = 3, g = 1, beta = 6 and 9, seeds 31..36, to t = 400,
   clusters by single linkage at chord 0.05 every 0.5). For every plateau (constant count k >= 2 for >= 5
   units, not starting at t = 0, ended within the run): duration against the smallest pair-alone time of
   eq. (6) from the cluster centres and sizes at the plateau's start, to chord 0.05.
   Expectation: ratio within [1/2, 2] for >= 80 % of plateaus, median within [0.7, 1.5].
R7a a pinned token that moves slowly (mobility eps): top rate of the two-pole state, n = 15 free and one
   slow token per pole, beta = 1.5 beta_c, eps = 1e-3, 1e-2, 1e-1. Expectation: positive for every
   eps > 0 and proportional to eps (rate/eps equal within 10 % between 1e-3 and 1e-2).
R7b discrete depth (no rule, descriptive): x <- normalise(x + eta*F), eta = 0.01, 0.1, 1, 2; opposite
   labels, n = 4, m = 1, beta = 1.5 beta_c, d = 3; every free token kicked by a random tangent vector of
   size a; largest a in {0.05,0.1,0.2,0.3,0.4,0.5} for which 5/5 seeds return (all within chord 0.05 of
   their own pole after total depth 2000)."""
import numpy as np, json, sys
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
from scipy.cluster.hierarchy import fcluster, linkage
g=1.0; out={}
def unit(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
def Ftok(X,P,beta,wX=None,wP=None):
    A=np.vstack([X,P]) if len(P) else X
    w=np.r_[np.ones(len(X)) if wX is None else wX, (np.ones(len(P)) if wP is None else wP)] if len(P) else (np.ones(len(X)) if wX is None else wX)
    S=beta*X@A.T; W=w[None,:]*np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
    return g*(M-(M*X).sum(1,keepdims=True)*X)
def fsym(phi,beta,th,n,m):
    a=np.array([0.0,phi,th-phi,th]); w=np.array([m,n,n,m])*np.exp(beta*np.cos(a-phi)); return g*(w*np.sin(a-phi)).sum()/w.sum()
# ---------- R1
def simplex(k,d):
    E=np.eye(k)-1.0/k; U,_,_=np.linalg.svd(E); P=E@U[:,:k-1]; X=np.zeros((k,d)); X[:,:k-1]=unit(P); return X
def tjac(X,fun,h=1e-6):
    k,d=X.shape; B=[]
    for i in range(k):
        Q,_=np.linalg.qr(np.c_[X[i],np.random.default_rng(i).standard_normal((d,d-1))]); B.append(Q[:,1:])
    J=np.zeros((k*(d-1),k*(d-1)))
    for i in range(k):
        for q in range(d-1):
            Fs=[]
            for s in (1,-1):
                Y=X.copy(); Y[i]=X[i]+s*h*B[i][:,q]; Y[i]/=np.linalg.norm(Y[i]); Fs.append(fun(Y))
            dF=(Fs[0]-Fs[1])/(2*h)
            for j in range(k): J[j*(d-1):(j+1)*(d-1),i*(d-1)+q]=B[j].T@dF[j]
    return J
rows=[]
for k in range(3,9):
    for beta in (0.7,2.5):
        d=k+1; X=simplex(k,d); num=np.sort(np.linalg.eigvals(tjac(X,lambda Y:Ftok(Y,np.zeros((0,d)),beta))).real)
        w=1/(np.exp(beta*k/(k-1))+k-1)
        pred=[g*k*w]*(d-k+1)+[g*k*w*((k-2)/(k-1)+beta*k/(k-1)**2)]*(k-1)+[2*g*beta*k*w/(k-1)]*(k*(k-3)//2)
        pred=np.sort(np.r_[pred,np.zeros(len(num)-len(pred))]); rows.append(dict(k=k,beta=beta,diff=float(np.abs(num-pred).max())))
out['R1']=dict(rows=rows,worst=max(r['diff'] for r in rows),passed=bool(max(r['diff'] for r in rows)<=1e-8))
# ---------- R2
rows=[]
for n in (4,15):
    bc=0.5*np.log(1+2*n); c3=fsym(1e-2,bc,np.pi,n,1)/1e-6; edges={}
    for fac in (1.0001,1.001,1.01,1.05,1.5,2.5):
        b=fac*bc; ps=np.linspace(1e-5,np.pi/2-1e-4,40000); v=np.array([fsym(p,b,np.pi,n,1) for p in ps])
        i=np.where(v[:-1]*v[1:]<0)[0]; edges[str(fac)]=float(brentq(lambda p:fsym(p,b,np.pi,n,1),ps[i[0]],ps[i[0]+1])) if len(i) else None
    r=[edges[str(f)]**2/(f-1) for f in (1.0001,1.001,1.01)]
    rows.append(dict(n=n,beta_c=bc,c3_at_beta_c=float(c3),edges=edges,edge2_over_excess=r,sqrt_law=bool(max(r)/min(r)<=1.2),subcritical=bool(c3>0)))
out['R2']=rows
# ---------- R3
rows=[]; d=3; e=np.array([1.,0,0]); rng=np.random.default_rng(183)
for n,m,fac in ((4,1,0.9),(15,1,0.97),(4,2,0.8),(8,1,0.5),(15,3,0.9)):
    beta=fac*0.5*np.log(1+2*n/m); P=np.array([e,-e]); wP=np.array([m,m],float)
    X0=unit(np.r_[np.tile(e,(n,1)),np.tile(-e,(n,1))]+1e-3*rng.standard_normal((2*n,d)))
    rhs=lambda t,y: Ftok(unit(y.reshape(-1,d)),P,beta,wP=wP).ravel()
    def ev(t,y):
        X=unit(y.reshape(-1,d)); return min(np.linalg.norm(X-e,axis=1).max(),np.linalg.norm(X+e,axis=1).max())-0.05
    ev.terminal=True
    s=solve_ivp(rhs,[0,1e6],X0.ravel(),events=ev,rtol=1e-8,atol=1e-11,method='LSODA')
    X=unit(s.y[:,-1].reshape(-1,d)); dp=np.linalg.norm(X-e,axis=1).max(); dm=np.linalg.norm(X+e,axis=1).max()
    rows.append(dict(n=n,m=m,beta_over_beta_c=fac,t_end=float(s.t[-1]),max_chord_to_plus=float(dp),max_chord_to_minus=float(dm),captured=bool(min(dp,dm)<=0.05+1e-9)))
out['R3']=dict(rows=rows,passed=bool(all(r['captured'] for r in rows)))
# ---------- R4
rows=[]; th=np.pi/2; pA=np.array([1.,0,0]); pB=np.array([0.,1,0]); rng=np.random.default_rng(1813)
for n in (4,15):
    def fmin(b):
        ps=np.linspace(1e-9,th/2*0.98,4001); return min(fsym(p,b,th,n,1) for p in ps)
    bs=np.linspace(0.2,40,2000); v=[fmin(b) for b in bs]; i=max(k for k in range(len(bs)-1) if v[k]>0>=v[k+1])
    from scipy.optimize import minimize_scalar
    fm=lambda b: minimize_scalar(lambda p:fsym(p,b,th,n,1),bounds=(1e-9,th/2*0.98),method='bounded',options=dict(xatol=1e-13)).fun
    bc=brentq(fm,bs[i],bs[i+1],xtol=1e-13); b=bc*(1-1e-3)
    pm=minimize_scalar(lambda p:fsym(p,b,th,n,1),bounds=(1e-9,th/2*0.98),method='bounded',options=dict(xatol=1e-13)).x
    Tint=quad(lambda p:1/fsym(p,b,th,n,1),0,0.9*th/2,points=[pm],limit=400,epsabs=0,epsrel=1e-9)[0]
    P=np.array([pA,pB]); X0=unit(np.r_[np.tile(pA,(n,1)),np.tile(pB,(n,1))]+1e-6*rng.standard_normal((2*n,d)))
    rhs=lambda t,y: Ftok(unit(y.reshape(-1,d)),P,b).ravel()
    def ev(t,y):
        c=unit(y.reshape(-1,d))[:n].mean(0); c/=np.linalg.norm(c); return np.arccos(np.clip(c@pA,-1,1))-0.9*th/2
    ev.terminal=True
    s=solve_ivp(rhs,[0,20*Tint],X0.ravel(),events=ev,rtol=1e-9,atol=1e-12,method='LSODA')
    T=float(s.t_events[0][0]) if len(s.t_events[0]) else None
    rows.append(dict(n=n,beta_c=bc,T_reduced=Tint,T_tokens=T,rel_diff=(abs(T-Tint)/Tint if T else None)))
out['R4']=dict(rows=rows,passed=bool(all(r['rel_diff'] is not None and r['rel_diff']<=0.02 for r in rows)))
# ---------- R5
def field_amb(x,n,d,beta,V):
    X=x.reshape(n,d); S=beta*X@X.T; A=np.exp(S-S.max(1,keepdims=True)); A/=A.sum(1,keepdims=True); Y=(A@X)@V.T
    return (Y-(Y*X).sum(1,keepdims=True)*X).ravel()
def num_eigs(n1,n2,d,beta,lam,k):
    n=n1+n2; X=np.zeros((n,d)); X[:n1,k]=1; X[n1:,k]=-1; x0=X.ravel(); h=1e-6; V=np.diag(lam); J=np.zeros((n*d,n*d))
    for c in range(n*d):
        ee=np.zeros(n*d); ee[c]=h; J[:,c]=(field_amb(x0+ee,n,d,beta,V)-field_amb(x0-ee,n,d,beta,V))/(2*h)
    return np.sort(np.linalg.eigvals(J).real)
def lemma10(n1,n2,d,beta,lam,k):
    lk=lam[k]; a1=np.exp(beta); a2=np.exp(-beta); b1=n1*a1+n2*a2; b2=n1*a2+n2*a1
    d1=(n1*a1-n2*a2)/b1; d2=(n2*a1-n1*a2)/b2; ev=[-2*d1*lk]*n1+[-2*d2*lk]*n2
    for j in range(d):
        if j==k: continue
        lj=lam[j]; a=-d1*lk+lj*n1*a1/b1; b=lj*n2*a2/b1; c=lj*n1*a2/b2; dd=-d2*lk+lj*n2*a1/b2
        r=np.sqrt((a-dd)**2+4*b*c); ev+=[(a+dd+r)/2,(a+dd-r)/2]
    ev+=[-d1*lk]*((n1-1)*(d-1))+[-d2*lk]*((n2-1)*(d-1)); return np.sort(np.array(ev))
rows=[]
cases=[(8,3,0.9,[1.0,0.7,0.4],0),(12,2,0.6,[1.0,0.9,0.5],0),(12,2,1.5,[1.0,0.9,0.5],0),(5,7,1.1,[1.3,0.2,0.8],0),
       (6,4,0.8,[1.0,0.7,0.4],1),(9,2,1.2,[1.0,0.7,0.4],2),(3,3,0.5,[1.2,1.0,0.3],1),(10,1,1.4,[1.0,0.6,0.6],0),
       (8,3,0.9,[1,1,1],0),(12,2,1.5,[1,1,1],0),(5,5,0.7,[1,1,1],0),(7,1,2.0,[1,1,1],0)]
for n1,n2,beta,lam,k in cases:
    lam=np.array(lam,float); diff=float(np.abs(num_eigs(n1,n2,3,beta,lam,k)-lemma10(n1,n2,3,beta,lam,k)).max())
    rows.append(dict(n1=n1,n2=n2,beta=beta,lam=lam.tolist(),axis=k,V_identity=bool(np.allclose(lam,1)),diff=diff))
out['R5']=dict(rows=rows,worst=max(r['diff'] for r in rows),passed=bool(max(r['diff'] for r in rows)<=1e-7))
# ---------- R6
def pair_time(n1,n2,th0,beta):
    te=2*np.arcsin(0.025)
    if th0<=te: return 0.0
    def rate(t):
        ee=np.exp(-beta*(1-np.cos(t))); return g*np.sin(t)*(n2*ee/(n1+n2*ee)+n1*ee/(n2+n1*ee))
    return quad(lambda t:1/rate(t),te,min(th0,np.pi-1e-9),limit=400)[0]
rows=[]; nt=32; ts=np.arange(0,400.01,0.5)
for beta in (6.0,9.0):
    for seed in range(31,37):
        r=np.random.default_rng(seed); X0=unit(r.standard_normal((nt,3)))
        s=solve_ivp(lambda t,y:Ftok(unit(y.reshape(nt,3)),np.zeros((0,3)),beta).ravel(),[0,400],X0.ravel(),t_eval=ts,rtol=1e-8,atol=1e-11,method='LSODA')
        Xs=[unit(c.reshape(nt,3)) for c in s.y.T]; labs=[fcluster(linkage(X,'single'),0.05,'distance') for X in Xs]; cnt=np.array([l.max() for l in labs])
        i=0
        while i<len(ts):
            j=i
            while j+1<len(ts) and cnt[j+1]==cnt[i]: j+=1
            if cnt[i]>=2 and i>0 and j<len(ts)-1 and ts[j]-ts[i]>=5:
                X=Xs[i]; L=labs[i]; C=unit(np.array([X[L==q].mean(0) for q in range(1,cnt[i]+1)])); sz=np.array([(L==q).sum() for q in range(1,cnt[i]+1)],float)
                pred=min(pair_time(sz[a],sz[b],np.arccos(np.clip(C[a]@C[b],-1,1)),beta) for a in range(len(sz)) for b in range(a+1,len(sz)))
                dur=ts[j]-ts[i]+0.5; rows.append(dict(beta=beta,seed=seed,k=int(cnt[i]),t0=float(ts[i]),duration=float(dur),pred=float(pred),ratio=float(dur/pred) if pred>0 else None))
            i=j+1
R=np.array([r['ratio'] for r in rows if r['ratio']])
out['R6']=dict(rows=rows,plateaus=len(rows),frac_inside=float(((R>=0.5)&(R<=2)).mean()) if len(R) else None,median=float(np.median(R)) if len(R) else None,
    min=float(R.min()) if len(R) else None,max=float(R.max()) if len(R) else None)
out['R6']['met']=bool(len(R)>0 and out['R6']['frac_inside']>=0.8 and 0.7<=out['R6']['median']<=1.5)
# ---------- R7a
n=15; bc=0.5*np.log(1+2*n); beta=1.5*bc; N=2*(n+1); s_=np.r_[np.ones(n+1),-np.ones(n+1)]
S=beta*np.outer(s_,s_); W=np.exp(S); W/=W.sum(1,keepdims=True); c=(W*np.outer(s_,s_)).sum(1); rows=[]
for eps in (0.0,1e-3,1e-2,1e-1,1.0):
    D=np.ones(N); D[n]=eps; D[-1]=eps; J=D[:,None]*(W-np.diag(c))
    if eps==0: J=np.delete(np.delete(J,[n,N-1],0),[n,N-1],1)
    rows.append(dict(eps=eps,top_rate=float(np.linalg.eigvals(J).real.max())))
r3=rows[1]['top_rate']/1e-3; r2=rows[2]['top_rate']/1e-2
out['R7a']=dict(rows=rows,rate_over_eps=[r3,r2],met=bool(all(r['top_rate']>0 for r in rows[1:]) and abs(r3-r2)/r3<=0.1))
# ---------- R7b
n=4; m=1; bc=0.5*np.log(1+2*n/m); beta=1.5*bc; P=np.array([e,-e]); own=np.r_[np.tile(e,(n,1)),np.tile(-e,(n,1))]; tab={}
for eta in (0.01,0.1,1.0,2.0):
    best=0.0
    for a in (0.05,0.1,0.2,0.3,0.4,0.5):
        ok=True
        for seed in range(5):
            r=np.random.default_rng(700+seed); K=r.standard_normal((2*n,3)); K-= (K*own).sum(1,keepdims=True)*own; K=a*K/np.linalg.norm(K,axis=1,keepdims=True)
            X=unit(own+K)
            for _ in range(int(2000/eta) if eta>=0.1 else 20000):
                X=unit(X+eta*Ftok(X,P,beta))
            if eta<0.1:  # continue the small step to depth 2000 cheaply with the ODE
                sol=solve_ivp(lambda t,y:Ftok(unit(y.reshape(-1,3)),P,beta).ravel(),[0,1800],X.ravel(),rtol=1e-8,atol=1e-10,method='LSODA'); X=unit(sol.y[:,-1].reshape(-1,3))
            if np.linalg.norm(X-own,axis=1).max()>=0.05: ok=False; break
        if ok: best=a
        else: break
    tab[str(eta)]=best
out['R7b']=dict(largest_kick_returning_5_of_5=tab,n=n,m=m,beta_over_beta_c=1.5)
json.dump(out,open('round2_checks.json','w'),indent=1)
for k,v in out.items():
    if isinstance(v,dict): print(k,{a:b for a,b in v.items() if a!='rows'})
    else: print(k,v)
