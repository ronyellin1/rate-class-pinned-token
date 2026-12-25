"""Round 16 (registered 25 Dec 2026, committed before any run).  LABELS OFF THE EIGEN-DIRECTIONS OF THE VALUE MAP.

Setting. V = diag(v, 1, 1) in d = 3, v < 1 (the paper's value-map case: strength v along e1, 1 across). Two opposite
labels at +-p, p = (cos a, sin a, 0): the labels make an angle a with the direction e1. m pinned and n free tokens per
label, gain 1. a = 0 is the case of the paper, with threshold  v tanh(beta) = n/(n+m).

Derived before the run (pencil only, nothing computed):
 (i) By the inversion x -> -x the two free clusters stay opposite. Put them at +-x, x at angle a+psi from e1. Then
       d(psi)/dt = F(psi) = [ 2n sinh(beta) (1-v) sin(th)cos(th) + 2m sinh(beta cos psi) (cos(th) sin(a) - v sin(th) cos(a)) ] / Z,
       th = a + psi,  Z = 2n cosh(beta) + 2m cosh(beta cos psi).
     For small a the resting point is   psi* = a (1-v)(n+m) / (v(n+m) - n),   independent of beta.
 (ii) The mode that loses stability at the threshold (both clusters turning toward each other) is odd under the
     inversion, the displaced state is even. So the bifurcation stays a pitchfork: the displaced state is at rest on
     both sides of the threshold. No saddle-node, no ghost.
 (iii) a -> -a is a symmetry, so the threshold is even in a: beta_c(a) - beta_c(0) is of order a^2.

REGISTERED. Cases (n, m, v): (4,1,0.9), (15,1,0.97), (8,2,0.9).  beta_c0 = atanh(n / ((n+m) v)).
 P1  psi*/a from the root of F within 2 % of (1-v)(n+m)/(v(n+m)-n) at a = 0.01, at beta = 1.5, 2 and 3 beta_c0 (nine numbers).
 P2  individual tokens in d = 3, started on their labels with a 1e-3 random tangent kick, beta = 1.5 beta_c0, a = 0.01 and 0.2:
     they come to rest with every free token within 1e-6 rad of the root of F (measured from its label, in the plane).
 P3  full Jacobian of the individual tokens at that resting state, a = 0.05, beta = 1.5 beta_c0: every eigenvalue negative.
 P4  beta_c(a) := where the largest eigenvalue of the full Jacobian at the displaced state is zero. Log-log slope of
     |beta_c(a) - beta_c(0)| against a within 2.0 +- 0.2 over a = 0.02, 0.04, 0.08, 0.16. Its sign is reported, not predicted.
 P5  at a = 0.1 and beta = beta_c(a) (1 -+ 1e-3): the displaced state exists on both sides (|F| < 1e-10 at the root and
     token field < 1e-8), the largest eigenvalue has opposite signs, and the two magnitudes agree within 10 %.
Not registered, reported: psi* at large a; the largest eigenvalue's direction (in or out of the plane); what the
reduced field does when v < n/(n+m).
"""
import numpy as np, json
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
CASES=[(4,1,0.9),(15,1,0.97),(8,2,0.9)]
def F(psi,a,b,n,m,v):
    th=a+psi; Z=2*n*np.cosh(b)+2*m*np.cosh(b*np.cos(psi))
    return (2*n*np.sinh(b)*(1-v)*np.sin(th)*np.cos(th)+2*m*np.sinh(b*np.cos(psi))*(np.cos(th)*np.sin(a)-v*np.sin(th)*np.cos(a)))/Z
def root(a,b,n,m,v):
    # first zero of F going from the label toward e2
    ps=np.linspace(0,np.pi/2-a,20001); f=F(ps,a,b,n,m,v)
    if a==0: return 0.0
    i=np.where(np.sign(f[:-1])*np.sign(f[1:])<0)[0]
    if len(i)==0: return None
    return brentq(F,ps[i[0]],ps[i[0]+1],args=(a,b,n,m,v),xtol=1e-15)
def setup(a,n,m,v):
    V=np.diag([v,1.,1.]); p=np.array([np.cos(a),np.sin(a),0.]); P=np.vstack([np.tile(p,(m,1)),np.tile(-p,(m,1))]); return V,p,P
def field(X,P,V,b):
    A=np.vstack([X,P]); S=b*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True)
    M=(W@A)@V; return M-(M*X).sum(1,keepdims=True)*X
def state(a,psi,n):
    x=np.array([np.cos(a+psi),np.sin(a+psi),0.]); return np.vstack([np.tile(x,(n,1)),np.tile(-x,(n,1))])
def jac(X,P,V,b):
    N=len(X); B=np.zeros((3*N,2*N))
    for i,x in enumerate(X):
        u=np.cross(x,[0,0,1.]); u/=np.linalg.norm(u); w=np.cross(x,u); B[3*i:3*i+3,2*i]=u; B[3*i:3*i+3,2*i+1]=w
    J=np.zeros((2*N,2*N)); h=1e-6
    def f(c):
        Y=X+(B@c).reshape(N,3); Y/=np.linalg.norm(Y,axis=1,keepdims=True); return field(Y,P,V,b).ravel()
    for k in range(2*N):
        e=np.zeros(2*N); e[k]=h; J[:,k]=B.T@(f(e)-f(-e))/(2*h)
    return J,B
def top(a,b,n,m,v):
    psi=root(a,b,n,m,v)
    if psi is None: return None,None,None
    V,p,P=setup(a,n,m,v); X=state(a,psi,n); J,B=jac(X,P,V,b); w,U=np.linalg.eig(J); k=np.argmax(w.real)
    d=(B@U[:,k].real).reshape(-1,3); outp=float(np.abs(d[:,2]).sum()/np.abs(d).sum())
    return float(w[k].real),psi,outp
def betac(a,n,m,v,b0):
    g=lambda b: top(a,b,n,m,v)[0]
    lo,hi=0.6*b0,1.6*b0
    return brentq(g,lo,hi,xtol=1e-12)
out={}
for (n,m,v) in CASES:
    key=f"{n},{m},{v}"; b0=float(np.arctanh(n/((n+m)*v))); lin=(1-v)*(n+m)/(v*(n+m)-n); R=dict(beta_c0=b0,psi_over_a_formula=lin)
    R['P1']=[dict(beta_over_bc0=k,ratio=root(0.01,k*b0,n,m,v)/0.01/lin) for k in (1.5,2,3)]
    R['P2']=[]
    for a in (0.01,0.2):
        b=1.5*b0; V,p,P=setup(a,n,m,v); rng=np.random.default_rng(16); X0=state(a,0.0,n)
        K=rng.standard_normal(X0.shape)*1e-3; K-=(K*X0).sum(1,keepdims=True)*X0; X0=X0+K; X0/=np.linalg.norm(X0,axis=1,keepdims=True)
        rhs=lambda t,y:(lambda Y:field(Y/np.linalg.norm(Y,axis=1,keepdims=True),P,V,b))(y.reshape(-1,3)).ravel()
        so=solve_ivp(rhs,[0,4000],X0.ravel(),rtol=1e-11,atol=1e-13,method='LSODA'); X=so.y[:,-1].reshape(-1,3); X/=np.linalg.norm(X,axis=1,keepdims=True)
        sgn=np.r_[np.ones(n),-np.ones(n)][:,None]; Y=X*sgn; ang=np.arctan2(Y[:,1],Y[:,0])-a
        R['P2'].append(dict(a=a,root=root(a,b,n,m,v),token_angle_min=float(ang.min()),token_angle_max=float(ang.max()),max_out_of_plane=float(np.abs(Y[:,2]).max()),field_norm=float(np.abs(field(X,P,V,b)).max())))
    lam,psi,outp=top(0.05,1.5*b0,n,m,v); J,_=jac(state(0.05,psi,n),*setup(0.05,n,m,v)[2:0:-1][::-1],1.5*b0) if False else (None,None)
    V,p,P=setup(0.05,n,m,v); Jm,_=jac(state(0.05,psi,n),P,V,1.5*b0); R['P3']=dict(max_real=float(np.linalg.eigvals(Jm).real.max()),psi=psi)
    bc0num=betac(0.0,n,m,v,b0); aa=[0.02,0.04,0.08,0.16]; bcs=[betac(a,n,m,v,b0) for a in aa]
    dif=[bc-bc0num for bc in bcs]; sl=float(np.polyfit(np.log(aa),np.log(np.abs(dif)),1)[0])
    R['P4']=dict(beta_c0_numeric=bc0num,a=aa,beta_c=bcs,diff=dif,slope=sl)
    bc=betac(0.1,n,m,v,b0); P5=[]
    for s in (-1,1):
        b=bc*(1+s*1e-3); lam,psi,outp=top(0.1,b,n,m,v); V,p,P=setup(0.1,n,m,v)
        P5.append(dict(side=s,beta=b,psi=psi,F=float(F(psi,0.1,b,n,m,v)),token_field=float(np.abs(field(state(0.1,psi,n),P,V,b)).max()),top=lam,top_mode_out_of_plane_share=outp))
    R['P5']=dict(beta_c=bc,sides=P5)
    R['descriptive_large_a']=[dict(a=a,psi=root(a,1.5*b0,n,m,v)) for a in (0.1,0.3,np.pi/4,1.2)]
    out[key]=R; print(key,json.dumps(R,indent=0)[:1500])
# descriptive: v below n/(n+m): zeros of F at a = 0 and a = 0.05
n,m=4,1; desc=[]
for v in (0.85,0.8,0.78,0.7):
    for a in (0.0,0.05):
        b=3.0; ps=np.linspace(-np.pi/2-a+1e-6,np.pi/2-a-1e-6,40001); f=F(ps,a,b,n,m,v); i=np.where(np.sign(f[:-1])*np.sign(f[1:])<0)[0]
        zs=[brentq(F,ps[k],ps[k+1],args=(a,b,n,m,v)) for k in i]; h=1e-6
        desc.append(dict(v=v,a=a,beta=b,zeros=[(float(z),'stable' if F(z+h,a,b,n,m,v)<F(z-h,a,b,n,m,v) else 'unstable') for z in zs]))
out['descriptive_v_below']=desc; print(desc)
json.dump(out,open('round16_value_misaligned.json','w'),indent=1)
