"""Round 22 (registered 25 Dec 2026, committed before its run).  THREE LABELS AT 120 DEGREES WITH m PINNED TOKENS EACH.
The paper's eq. (three) is for one pinned token per label. Derived now (pencil), the same calculation with m pinned
and n free tokens on each of three labels at 120 degrees on a great circle, V = I: the state is stable iff
        m e^{1.5 beta} > (3n + 2m)(0.5 + 0.75 beta),
which for m = 1 is eq. (three), and which depends on the counts only through n/m.
REGISTERED: for (n, m) = (8,2), (12,3), (2,2), (6,3), (5,2), (30,2), the beta at which the largest eigenvalue of the full
Jacobian of the individual free tokens in d = 3 is zero equals the root of the formula within 1e-6 (relative).
"""
import numpy as np, json
from scipy.optimize import brentq
def field(X,P,b):
    A=np.vstack([X,P]); S=b*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A; return M-(M*X).sum(1,keepdims=True)*X
def top(b,n,m):
    L=np.array([[np.cos(2*np.pi*k/3),np.sin(2*np.pi*k/3),0.] for k in range(3)]); X=np.repeat(L,n,axis=0); P=np.repeat(L,m,axis=0); N=len(X); B=np.zeros((3*N,2*N))
    for i,x in enumerate(X):
        u=np.cross(x,[0,0,1.]); u/=np.linalg.norm(u); w=np.cross(x,u); B[3*i:3*i+3,2*i]=u; B[3*i:3*i+3,2*i+1]=w
    J=np.zeros((2*N,2*N)); h=1e-6
    def f(c):
        Y=X+(B@c).reshape(N,3); Y/=np.linalg.norm(Y,axis=1,keepdims=True); return field(Y,P,b).ravel()
    for k in range(2*N):
        e=np.zeros(2*N); e[k]=h; J[:,k]=B.T@(f(e)-f(-e))/(2*h)
    return np.linalg.eigvals(J).real.max()
out=[]
for n,m in [(8,2),(12,3),(2,2),(6,3),(5,2),(30,2)]:
    form=brentq(lambda q:m*np.exp(1.5*q)-(3*n+2*m)*(0.5+0.75*q),1e-3,30); num=brentq(lambda q:top(q,n,m),0.5*form,1.6*form,xtol=1e-11)
    out.append(dict(n=n,m=m,formula=form,numeric=num,rel=abs(num/form-1),met=bool(abs(num/form-1)<=1e-6))); print(n,m,'formula %.8f numeric %.8f rel %.1e'%(form,num,abs(num/form-1)))
json.dump(out,open('round22_three_labels_m.json','w'),indent=1)
