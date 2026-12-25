"""Round 17 (registered 25 Dec 2026, committed before any run).  (A) A GENERAL SYMMETRIC VALUE MAP.  (B) WHICH LIMIT BINDS.

(A) V = diag(v1, v2, v3), three different strengths, d = 3. Two opposite labels at +-p, m pinned and n free tokens per
label. p is close to e1 and off it in both other directions: p ~ (1, W2, W3) normalised, W2, W3 small.
Derived before the run (pencil): the inversion keeps the free clusters opposite, at +-x; at first order the two
transverse directions do not mix, and the component of the turn along e_k is
        phi_k = W_k (v_k - v_1)(n+m) / (v_1 (n+m) - v_k n),        k = 2, 3,
independent of beta: toward e_k if it is stronger than e1, back toward e1 if it is weaker.
REGISTERED, cases (n, m, v1, v2, v3): (4,1,0.9,1.0,0.8), (15,1,0.97,1.0,0.9), (4,1,1.0,0.9,0.8); W2 = 0.01, W3 = 0.007;
beta = 2 and 3 times beta_c0 = atanh(max(v2,v3) n / ((n+m) v1))  (the axis threshold of the paper's eq. (rate)).
 A1  both components of the turn of the resting state (root of the reduced two-cluster field) within 2 % of the formula.
 A2  individual tokens started on the labels with a 1e-3 kick come to rest within 1e-6 of that root (every free token).
 A3  with W2 = 0.1, W3 = 0.07: the resting state exists 0.1 % above and below its threshold beta_c (largest eigenvalue
     of the full Jacobian zero), and that eigenvalue has opposite signs with sizes equal within 10 %: still a pitchfork.

(B) Back to V = diag(v, 1, 1), labels at angle a from e1 in the e1-e2 plane (round 16). The turned state is lost at
v_fold(a) (round 16b). Question: is it stable against every other mode down to the fold?
REGISTERED, for (n,m) = (4,1) and (15,1), beta = 3 and 6, a = 5 and 10 degrees (eight cases): at v = v_fold (1 + 1e-3)
 B1  the largest eigenvalue of the full Jacobian is negative and belongs to the mode in which the two clusters turn
     together in the plane (parity under the inversion: even), and
 B2  every other eigenvalue is below it.
Reported, no rule: the same at a = 1 degree; and for (4,1), a = 5 degrees, the two limits against beta = 1.2, 1.5, 2, 3, 4, 6:
v_fold, and v_app = the v at which a mode other than the common turn reaches zero on the turned state (if above v_fold).
"""
import numpy as np, json
from scipy.optimize import brentq, fsolve, minimize_scalar
from scipy.integrate import solve_ivp
def field(X,P,V,b):
    A=np.vstack([X,P]); S=b*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True)
    M=(W@A)@V; return M-(M*X).sum(1,keepdims=True)*X
def unit(x): return x/np.linalg.norm(x)
def pins(p,m): return np.vstack([np.tile(p,(m,1)),np.tile(-p,(m,1))])
def state(x,n): return np.vstack([np.tile(x,(n,1)),np.tile(-x,(n,1))])
def rest(p,n,m,V,b,x0=None):
    """root of the reduced field for opposite clusters at +-x; unknowns: two tangent coordinates at p"""
    u=unit(np.cross(p,[0,0,1.])) if abs(p[2])<0.9 else unit(np.cross(p,[0,1.,0])); w=np.cross(p,u); P=pins(p,m)
    def g(c):
        x=unit(p+c[0]*u+c[1]*w); f=field(state(x,1) if False else np.vstack([x,-x]),P,V,b) if False else None
        X=np.vstack([np.tile(x,(n,1)),np.tile(-x,(n,1))]); f=field(X,P,V,b)[0]
        return [f@u,f@w]
    c0=[0,0] if x0 is None else [x0@u,x0@w]
    c,info,ok,msg=fsolve(g,c0,xtol=1e-14,full_output=True)
    x=unit(p+c[0]*u+c[1]*w); return x,float(np.abs(g(c)).max())
def jac(X,P,V,b):
    N=len(X); B=np.zeros((3*N,2*N))
    for i,x in enumerate(X):
        r=[0,0,1.] if abs(x[2])<0.9 else [0,1.,0]; u=unit(np.cross(x,r)); w=np.cross(x,u); B[3*i:3*i+3,2*i]=u; B[3*i:3*i+3,2*i+1]=w
    J=np.zeros((2*N,2*N)); h=1e-6
    def f(c):
        Y=X+(B@c).reshape(N,3); Y/=np.linalg.norm(Y,axis=1,keepdims=True); return field(Y,P,V,b).ravel()
    for k in range(2*N):
        e=np.zeros(2*N); e[k]=h; J[:,k]=B.T@(f(e)-f(-e))/(2*h)
    return J,B
def spectrum(x,p,n,m,V,b):
    X=state(x,n); J,B=jac(X,pins(p,m),V,b); w,U=np.linalg.eig(J); o=np.argsort(-w.real); res=[]
    for k in o[:3]:
        d=(B@U[:,k].real).reshape(-1,3); a=d[:n].mean(0); c=d[n:].mean(0)
        even=float(np.linalg.norm(a-c)); odd=float(np.linalg.norm(a+c)); within=float(np.abs(d[:n]-a).max()+np.abs(d[n:]-c).max())
        res.append(dict(rate=float(w[k].real),common_turn_share=even/(even+odd+1e-300),within=within,out_of_plane=float(np.abs(d[:,2]).sum()/np.abs(d).sum())))
    return res
out={'A':{},'B':{}}
# ---------------- (A)
for (n,m,v1,v2,v3) in [(4,1,0.9,1.0,0.8),(15,1,0.97,1.0,0.9),(4,1,1.0,0.9,0.8)]:
    V=np.diag([v1,v2,v3]); b0=float(np.arctanh(max(v2,v3)*n/((n+m)*v1))); key=f"{n},{m},{v1},{v2},{v3}"; R=dict(beta_c0=b0,A1=[],A2=[])
    W2,W3=0.01,0.007; p=unit(np.array([1,W2,W3])); form=[W*(vk-v1)*(n+m)/(v1*(n+m)-vk*n) for W,vk in ((W2,v2),(W3,v3))]
    for k in (2,3):
        b=k*b0; x,res=rest(p,n,m,V,b); turn=[float(x[1]/x[0]-W2),float(x[2]/x[0]-W3)]
        R['A1'].append(dict(beta_over_bc0=k,turn=turn,formula=form,ratio=[turn[0]/form[0],turn[1]/form[1]],residual=res))
        rng=np.random.default_rng(17); X0=state(p,n); K=rng.standard_normal(X0.shape)*1e-3; K-=(K*X0).sum(1,keepdims=True)*X0; X0=X0+K; X0/=np.linalg.norm(X0,axis=1,keepdims=True); P=pins(p,m)
        rhs=lambda t,y:(lambda Y:field(Y/np.linalg.norm(Y,axis=1,keepdims=True),P,V,b))(y.reshape(-1,3)).ravel()
        so=solve_ivp(rhs,[0,6000],X0.ravel(),rtol=1e-11,atol=1e-13,method='LSODA'); X=so.y[:,-1].reshape(-1,3); X/=np.linalg.norm(X,axis=1,keepdims=True)
        R['A2'].append(dict(beta_over_bc0=k,max_dist_to_root=float(np.abs(X-state(x,n)).max()),field=float(np.abs(field(X,P,V,b)).max())))
    p=unit(np.array([1,0.1,0.07]))
    def top(b):
        x,res=rest(p,n,m,V,b); return spectrum(x,p,n,m,V,b)[0]['rate']
    bs=np.linspace(0.5*b0,2.0*b0,61); ts=[top(b) for b in bs]; i=[k for k in range(60) if ts[k]>0>ts[k+1]]
    if i:
        bc=brentq(top,bs[i[-1]],bs[i[-1]+1],xtol=1e-12); sides=[]
        for s in (-1,1):
            b=bc*(1+s*1e-3); x,res=rest(p,n,m,V,b); sp=spectrum(x,p,n,m,V,b)[0]; sides.append(dict(side=s,residual=res,top=sp['rate'],common_turn_share=sp['common_turn_share'],turn_from_label=float(np.arccos(np.clip(x@p,-1,1)))))
        R['A3']=dict(beta_c=bc,beta_c0=b0,sides=sides)
    else: R['A3']=dict(no_crossing=True,tops=ts)
    out['A'][key]=R; print('A',key,json.dumps(R)[:900])
# ---------------- (B)
def F(psi,a,b,n,m,v):
    th=a+psi; Z=2*n*np.cosh(b)+2*m*np.cosh(b*np.cos(psi))
    return (2*n*np.sinh(b)*(1-v)*np.sin(th)*np.cos(th)+2*m*np.sinh(b*np.cos(psi))*(np.cos(th)*np.sin(a)-v*np.sin(th)*np.cos(a)))/Z
def minF(v,a,b,n,m):
    ps=np.linspace(0,1.0,20001); f=F(ps,a,b,n,m,v); k=int(np.argmin(f)); lo,hi=ps[max(k-1,0)],ps[min(k+1,len(ps)-1)]
    r=minimize_scalar(F,bounds=(lo,hi),args=(a,b,n,m,v),method='bounded',options=dict(xatol=1e-14)); return min(float(r.fun),float(f[k]))
def vfold(a,b,n,m): return brentq(lambda v:minF(v,a,b,n,m),n/(n+m)+1e-12,0.9999,xtol=1e-14)
def node(a,b,n,m,v):
    ps=np.linspace(0,1.0,20001); f=F(ps,a,b,n,m,v); i=np.where((f[:-1]>0)&(f[1:]<=0))[0]
    return None if len(i)==0 else brentq(F,ps[i[0]],ps[i[0]+1],args=(a,b,n,m,v),xtol=1e-15)
def spec_plane(a,b,n,m,v):
    psi=node(a,b,n,m,v)
    if psi is None: return None,None
    p=np.array([np.cos(a),np.sin(a),0.]); x=np.array([np.cos(a+psi),np.sin(a+psi),0.]); return spectrum(x,p,n,m,np.diag([v,1.,1.]),b),psi
for (n,m) in ((4,1),(15,1)):
    for b in (3.0,6.0):
        for deg in (1,5,10):
            a=np.radians(deg); vf=vfold(a,b,n,m); sp,psi=spec_plane(a,b,n,m,vf*(1+1e-3))
            out['B'][f"{n},{m},beta{b},{deg}deg"]=dict(v_fold=vf,psi=psi,top3=sp,v_axis_threshold=n/((n+m)*np.tanh(b)))
            print('B',n,m,b,deg,'vfold %.4f psi %.3f'%(vf,psi),[(round(s['rate'],5),round(s['common_turn_share'],2),round(s['out_of_plane'],2)) for s in sp])
tab=[]
n,m,a=4,1,np.radians(5)
for b in (1.2,1.5,2,3,4,6):
    vf=vfold(a,b,n,m)
    def other(v):
        sp,psi=spec_plane(a,b,n,m,v)
        return max(s['rate'] for s in sp if s['common_turn_share']<0.5)
    vs=np.linspace(vf*(1+1e-4),0.9995,60); oo=[other(v) for v in vs]; k=[i for i in range(59) if oo[i]>0>oo[i+1]]
    vapp=brentq(other,vs[k[-1]],vs[k[-1]+1],xtol=1e-10) if k else None
    tab.append(dict(beta=b,v_fold=vf,v_app=vapp,other_mode_rate_just_above_fold=oo[0],v_axis_threshold=n/((n+m)*np.tanh(b))))
    print('table beta',b,'v_fold %.4f'%vf,'v_app',vapp,'other@fold %.4f'%oo[0],'axis thr %.4f'%(n/((n+m)*np.tanh(b))))
out['B_table']=tab
json.dump(out,open('round17_value_general.json','w'),indent=1)
