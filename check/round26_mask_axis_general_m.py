"""Round 26. The threshold on the axis under the causal mask, for m pinned tokens per pole (the text had m = 1).
Claim derived from eq. (axis): a free token with n_own earlier free tokens at its own pole and n_opp at the other has
rate g[-(n_own+m)e^b + (n_opp+m)e^-b]/Z, Z = (n_own+m+1)e^b + (n_opp+m)e^-b, so it is stable iff
e^{2b} > (n_opp+m)/(n_own+m). Worst order (one pole first): b > (1/2)ln(1+n/m). Alternating: b > (1/2)ln(1+1/m).
Check: the eigenvalues of a finite-difference Jacobian of the masked flow (individual tokens, d = 3) against the
per-token rates, and the sign change of the largest one against the two thresholds.
Pass rule written before the run: largest |difference| below 1e-6 in every case; largest rate negative 1% above the
stated threshold and positive 1% below it, in every case."""
import numpy as np, json, itertools
def field(X,P,beta):                       # X free tokens in order (n,3); P pinned (p,3); mask: token i sees P, X[:i+1]
    F=np.zeros_like(X)
    for i in range(len(X)):
        Y=np.vstack([P,X[:i+1]]); w=np.exp(beta*Y@X[i]); w/=w.sum(); xb=w@Y
        F[i]=xb-(xb@X[i])*X[i]
    return F
def rates_fd(order,m,beta,h=1e-6):
    e=np.array([0,0,1.0]); P=np.vstack([np.tile(e,(m,1)),np.tile(-e,(m,1))]); X=np.array([e if s>0 else -e for s in order],float)
    n=len(order); J=np.zeros((2*n,2*n)); T=np.array([[1.0,0,0],[0,1.0,0]])      # tangent basis at +-e
    for j in range(n):
        for a in range(2):
            Xp=X.copy(); Xp[j]=X[j]+h*T[a]; Xp[j]/=np.linalg.norm(Xp[j]); Xm=X.copy(); Xm[j]=X[j]-h*T[a]; Xm[j]/=np.linalg.norm(Xm[j])
            dF=(field(Xp,P,beta)-field(Xm,P,beta))/(2*h); J[:,2*j+a]=(dF@T.T).reshape(-1)
    return np.sort(np.linalg.eigvals(J).real)
def rates_formula(order,m,beta):
    out=[]
    for i,s in enumerate(order):
        own=sum(1 for t in order[:i] if t==s); opp=i-own
        Z=(own+m+1)*np.exp(beta)+(opp+m)*np.exp(-beta); out+= [(-(own+m)*np.exp(beta)+(opp+m)*np.exp(-beta))/Z]*2
    return np.sort(out)
res=[]; worst=0
for n,m in ((4,1),(4,2),(4,3),(8,2),(6,4)):
    for name,order,bc in (('one pole first',[1]*n+[-1]*n,0.5*np.log(1+n/m)),('alternating',[1,-1]*n,0.5*np.log(1+1/m))):
        for f in (0.99,1.01,1.5):
            b=f*bc; fd=rates_fd(order,m,b); fo=rates_formula(order,m,b); d=float(np.max(np.abs(fd-fo))); worst=max(worst,d)
            res.append(dict(n=n,m=m,order=name,beta_over_threshold=f,threshold=float(bc),largest_rate=float(fd[-1]),max_abs_diff=d))
ok_diff=worst<1e-6; ok_sign=all((r['largest_rate']>0)==(r['beta_over_threshold']<1) for r in res)
json.dump(dict(cases=res,largest_difference=worst,verdict_difference='met' if ok_diff else 'not met',verdict_sign='met' if ok_sign else 'not met'),open('round26_mask_axis_general_m.json','w'),indent=1)
print('cases',len(res),'largest difference',worst,'diff:',ok_diff,'sign:',ok_sign)
for r in res[:6]: print(r)
