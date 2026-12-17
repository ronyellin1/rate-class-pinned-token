"""Check of the axis rule (18 Dec 2026, cluster-lifetime chat).
Claim A: all tokens at +-e, e an eigenvector of symmetric V (eigenvalue lam_par). Then the tangent
Jacobian of the free tokens is the direct sum, over the other eigen-directions k of V, of
    g*(lam_k*W_ff - lam_par*C),  W_ff = attention among free tokens, C = diag(x_i . m_i).
Claim B: regular simplex of k clusters is at rest iff V is scalar (mu) on their span; then the
out-of-span rates are g*(nu - mu*(w0-w)) once and g*(nu-mu)*(w0-w) (k-1 times) per out direction
with eigenvalue nu, and the in-span spectrum is mu times the V=I one.
Finite-difference Jacobian against the formulas. Seed fixed. Output: axis_rule_check.json"""
import numpy as np, json
rng=np.random.default_rng(20261218); g=1.0
def field(X,free,V,beta,mask,order):
    N=len(X); S=beta*X@X.T
    if mask:  # token i sees pinned tokens and free tokens with order<=its own
        vis=np.ones((N,N),bool)
        for i in range(N):
            for j in range(N):
                if free[j] and free[i] and order[j]>order[i]: vis[i,j]=False
        S=np.where(vis,S,-np.inf)
    W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True)
    M=W@X; F=g*(M@V.T); F-= (F*X).sum(1,keepdims=True)*X
    F[~free]=0; return F,W,M
def tangent_jac(X,free,V,beta,mask,order,h=1e-6):
    d=X.shape[1]; idx=np.where(free)[0]; bases={}
    for i in idx:
        Q,_=np.linalg.qr(np.c_[X[i],rng.standard_normal((d,d-1))]); bases[i]=Q[:,1:]
    n=len(idx); J=np.zeros((n*(d-1),n*(d-1)))
    for a,i in enumerate(idx):
        for q in range(d-1):
            Fs=[]
            for s in (+1,-1):
                Y=X.copy(); Y[i]=X[i]+s*h*bases[i][:,q]; Y[i]/=np.linalg.norm(Y[i])
                Fs.append(field(Y,free,V,beta,mask,order)[0])
            dF=(Fs[0]-Fs[1])/(2*h)
            for b,j in enumerate(idx): J[b*(d-1):(b+1)*(d-1),a*(d-1)+q]=bases[j].T@dF[j]
    return J
out={"A":[], "B":[]}
# ---- Claim A
for case in range(24):
    d=int(rng.choice([3,4,6])); n=int(rng.integers(2,7)); m=int(rng.integers(0,4)); beta=float(rng.uniform(0.3,3))
    mask=bool(case%2); lam=np.r_[rng.uniform(0.3,1.5),rng.uniform(0.2,1.6,d-1)]
    if case%3==0: lam[:]=1.0
    V=np.diag(lam); sg=rng.choice([-1.,1.],n+m); X=np.zeros((n+m,d)); X[:,0]=sg
    free=np.r_[np.ones(n,bool),np.zeros(m,bool)]; order=np.r_[rng.permutation(n),-np.ones(m)]
    F,W,M=field(X,free,V,beta,mask,order)
    Wff=W[:n,:n]; C=np.diag((X[:n]*M[:n]).sum(1))
    pred=np.concatenate([np.linalg.eigvals(g*(lam[k]*Wff-lam[0]*C)) for k in range(1,d)])
    num=np.linalg.eigvals(tangent_jac(X,free,V,beta,mask,order))
    # greedy nearest matching, no rounding
    rem=list(num); err=0.0
    for p in pred:
        j=int(np.argmin([abs(p-r) for r in rem])); err=max(err,abs(p-rem[j])); rem.pop(j)
    err=float(err)
    out["A"].append(dict(case=case,d=d,n_free=n,m_pinned=m,beta=round(beta,3),mask=mask,V_identity=bool(case%3==0),
        residual_field=float(np.abs(F).max()),max_abs_eig_diff=err,max_rate=float(num.real.max())))
# ---- Claim B
def simplex(k,d):
    E=np.eye(k)-1.0/k; U,_,_=np.linalg.svd(E); B=U[:,:k-1]          # k points in R^(k-1)
    P=E@B; P/=np.linalg.norm(P,axis=1,keepdims=True); X=np.zeros((k,d)); X[:,:k-1]=P; return X
for k in (3,4,5):
    for beta in (1.0,3.0):
        d=k+2; X=simplex(k,d); free=np.ones(k,bool); order=np.arange(k)
        mu=0.8; nus=np.array([1.3,0.5,0.9])[:d-k+1]
        V=np.diag(np.r_[mu*np.ones(k-1),nus])
        F,W,M=field(X,free,V,beta,False,order); w0=W[0,0]; w=W[0,1]
        num=np.sort(np.linalg.eigvals(tangent_jac(X,free,V,beta,False,order)).real)
        VI=np.eye(d); numI=np.linalg.eigvals(tangent_jac(X,free,VI,beta,False,order)).real
        # in-span spectrum at V=I: remove the out-of-span part (k*w once, 0 (k-1) times, per out direction)
        ww=1/(np.exp(beta*k/(k-1))+k-1)
        fam=[g*k*ww*((k-2)/(k-1)+beta*k/(k-1)**2)]*(k-1)+[g*2*beta*k*ww/(k-1)]*(k*(k-3)//2)
        nrot=(k-1)*(k-2)//2
        pred=[mu*f for f in fam]+[0.0]*nrot
        for nu in nus: pred+= [g*(nu-mu*(w0-w))]+[g*(nu-mu)*(w0-w)]*(k-1)
        pred=np.sort(np.array(pred)); err=float(np.abs(pred-num).max()) if len(pred)==len(num) else None
        # generic symmetric V: is the simplex at rest?
        A=rng.standard_normal((d,d)); Vg=np.eye(d)+0.3*(A+A.T)/2
        Fg=field(X,free,Vg,beta,False,order)[0]
        out["B"].append(dict(k=k,d=d,beta=beta,residual_field_scalar_on_span=float(np.abs(F).max()),
            n_pred=len(pred),n_num=len(num),max_abs_eig_diff=err,residual_field_generic_V=float(np.abs(Fg).max())))
out["summary"]=dict(A_cases=len(out["A"]),A_worst=max(r["max_abs_eig_diff"] for r in out["A"]),
    B_cases=len(out["B"]),B_worst=max((r["max_abs_eig_diff"] or 9) for r in out["B"]),
    B_generic_V_min_residual=min(r["residual_field_generic_V"] for r in out["B"]))
json.dump(out,open("axis_rule_check.json","w"),indent=1); print(json.dumps(out["summary"],indent=1))
for r in out["B"]: print(r)
