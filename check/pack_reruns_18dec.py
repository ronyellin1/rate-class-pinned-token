"""Reruns, 18 Dec 2026, of three pack numbers the draft uses or flags (no new prediction; pass = the pack's
statement reproduces). (a) asymptotic two-cluster lifetime against the exact integral, equal sizes, to
chord 0.05, alpha = 0 and -0.5, beta = 4..10. (b) masked condition e^(2beta) > (b+1)/(a+1): rate from the
axis matrix changes sign there. (c) three pinned labels at 120 deg, n free on each, circle and d = 3:
beta_c from the sign of the largest eigenvalue of the reduced Jacobian against the pack formula
e^(1.5 beta) = (n+1)(1+1.5 beta) + n(0.5+0.75 beta). Verification, not measurement."""
import numpy as np, json
from scipy.integrate import quad
from scipy.optimize import brentq
out={}
# (a)
g=1.0; th_end=2*np.arcsin(0.025); rows=[]
for alpha in (0.0,-0.5):
    for beta in (4,6,8,10):
        th0=np.arccos(alpha)
        rate=lambda th:2*g*np.sin(th)/(1+np.exp(beta*(1-np.cos(th))))
        T=quad(lambda t:1/rate(t),th_end,th0,limit=300)[0]
        A=np.exp(beta*(1-alpha))/(g*beta*(1-alpha**2)*2)
        rows.append(dict(alpha=alpha,beta=beta,T_exact=T,T_asym=A,rel_err=abs(A-T)/T))
out['a']=rows
# (b) masked: token with one pin per pole, a earlier own, b earlier other, itself
rows=[]
for a,b in ((0,3),(1,5),(2,2),(0,15),(4,1)):
    def rate(beta):
        Z=(a+2)*np.exp(beta)+(b+1)*np.exp(-beta); return np.exp(beta)/Z-((a+2)*np.exp(beta)-(b+1)*np.exp(-beta))/Z
    ex=0.5*np.log((b+1)/(a+1))
    num=brentq(rate,-5,10,xtol=1e-13)
    rows.append(dict(a=a,b=b,beta_c_formula=ex,beta_c_from_matrix=num,diff=abs(ex-num)))
out['b']=rows
# (c) three labels
def bc_three(n,d):
    ang=np.array([0,2*np.pi/3,4*np.pi/3]); P=np.zeros((3,d)); P[:,0]=np.cos(ang); P[:,1]=np.sin(ang)
    def F(X,beta):
        A=np.vstack([X,P]); w=np.r_[n*np.ones(3),np.ones(3)]
        S=beta*X@A.T; W=w[None,:]*np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
        return M-(M*X).sum(1,keepdims=True)*X
    def lam(beta,h=1e-6):
        B=[]
        for i in range(3):
            Q,_=np.linalg.qr(np.c_[P[i],np.eye(d)[:, :d-1]+0.1]); B.append(Q[:,1:])
        J=np.zeros((3*(d-1),3*(d-1)))
        for i in range(3):
            for q in range(d-1):
                Fs=[]
                for s in (1,-1):
                    X=P.copy(); X[i]=P[i]+s*h*B[i][:,q]; X[i]/=np.linalg.norm(X[i]); Fs.append(F(X,beta))
                dF=(Fs[0]-Fs[1])/(2*h)
                for j in range(3): J[j*(d-1):(j+1)*(d-1),i*(d-1)+q]=B[j].T@dF[j]
        return np.linalg.eigvals(J).real.max()
    num=brentq(lam,0.3,8,xtol=1e-10)
    ex=brentq(lambda b:np.exp(1.5*b)-(n+1)*(1+1.5*b)-n*(0.5+0.75*b),0.3,12)
    return num,ex
rows=[]
for n in (1,4,15):
    for d in (2,3):
        num,ex=bc_three(n,d); rows.append(dict(n=n,d=d,beta_c_numeric=num,beta_c_formula=ex,diff=abs(num-ex)))
out['c']=rows
json.dump(out,open('pack_reruns_18dec.json','w'),indent=1)
for k in 'abc':
    for r in out[k]: print(k,{a:(round(v,5) if isinstance(v,float) else v) for a,v in r.items()})
