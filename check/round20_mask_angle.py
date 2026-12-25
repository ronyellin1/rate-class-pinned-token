"""Round 20 (registered 25 Dec 2026, committed before any run).  THE CAUSAL MASK, LABELS AT AN ANGLE.

Setting: two labels at angle th on a circle (A at 0, B at th), one pinned token on each, V = I, gain 1. Free tokens come
in an order; under the mask token i attends to the pinned tokens, to the free tokens before it and to itself.
Derived before the run (pencil):
 (a) Token i feels only what is before it, and nothing before it feels token i. So the state is built token by token:
     token i is ONE particle in the fixed field of its predecessors,
        f_i(phi) = sum_j w_j e^{beta cos(a_j - phi)} sin(a_j - phi) / (sum_j w_j e^{beta cos(a_j - phi)} + e^{beta}),
     and the Jacobian is triangular, so its eigenvalues are the slopes f_i'.
 (b) The first free token sees the two pinned tokens only. By symmetry the midpoint th/2 is always a resting point,
     and it is stable below      beta_1 = cos(th/2) / sin^2(th/2).
     Above beta_1 the token rests on its label's side; it reaches the midpoint continuously (a pitchfork at the
     midpoint): no jump and no ghost for this token.
 (c) A token with total weight 1 on its own label and rho > 1 on the other (predecessors taken on their labels) loses
     its resting point in a saddle-node. For close labels beta_c th^2 -> C_m(rho), the root of
        max over 0 < x < 1/2 of [ x e^{-C x^2/2} - rho (1-x) e^{-C (1-x)^2/2} ] = 0;      C_m(1) = 4 by (b).
REGISTERED.
 M1  slope of f_1 at the midpoint changes sign at beta_1 (1 +- 1e-6), th = pi/3, pi/2, 2pi/3; and the distance of token 1's
     resting point from the midpoint scales as (beta - beta_1)^(0.5 +- 0.05) over relative distances 1e-5..1e-3.
 M2  single token, weights 1 and rho on labels: beta_c th^2 within 2 % of C_m(rho) at th = 0.1, rho = 2, 5, 16; and
     beta_1 th^2 within 0.5 % of 4 at th = 0.1.
 M3  full masked flow of individual tokens in d = 3, n = 4 free tokens per label, th = pi/2 and 2pi/3, two orders
     (alternating A B A B ..; worst: the four of B first, then the four of A). With beta_M the largest beta at which
     the token-by-token construction fails: at 1.05 beta_M every token, started on its label with a 1e-3 kick, comes to
     rest within 1e-6 rad of its constructed position; at 0.97 beta_M the token at which the construction fails is the
     first to be more than th/2 from its label.
 M4  for that token, where it is lost by a saddle-node (not token 1): passage time below beta_M with slope -0.50 +- 0.05.
Reported, no rule: beta_M for the two orders next to the unmasked threshold (4.785 at pi/2, 2.813 at 2pi/3, n = 4).
"""
import numpy as np, json
from scipy.optimize import brentq, minimize_scalar
from scipy.integrate import solve_ivp
def fld(phi,beta,ang,w):
    d=np.asarray(ang)[None,:]-np.atleast_1d(phi)[:,None]; e=np.asarray(w)[None,:]*np.exp(beta*(np.cos(d)-1)); return (e*np.sin(d)).sum(1)/(e.sum(1)+1.0)
def node(lab,beta,th,ang,w):
    """stable resting point of one token on its own half; lab 0: (0, th/2), lab 1: (th/2, th)"""
    g=np.linspace(1e-9,th/2-1e-9,4001) if lab==0 else np.linspace(th-1e-9,th/2+1e-9,4001); f=fld(g,beta,ang,w)
    s=f if lab==0 else -f      # s>0 means moving away from the own label
    # defect fixed after the first run stopped (committed with reason): at large beta the resting point is closer to the
    # label than the first grid point (1e-9), and was reported as absent. Now the label itself is the first grid point.
    lab_ang=0.0 if lab==0 else th; s0=fld(lab_ang,beta,ang,w)[0]*(1 if lab==0 else -1)
    if s0>0 and s[0]<=0: return brentq(lambda p:fld(p,beta,ang,w)[0],lab_ang,g[0],xtol=1e-300,rtol=1e-15)
    i=np.where((s[:-1]>0)&(s[1:]<=0))[0]
    if len(i)==0: return None
    return brentq(lambda p:fld(p,beta,ang,w)[0],g[i[0]],g[i[0]+1],xtol=1e-15)
def build(order,beta,th):
    ang=[0.0,th]; w=[1.0,1.0]; pos=[]
    for k,lab in enumerate(order):
        p=node(lab,beta,th,ang,w)
        if p is None: return None,k
        pos.append(p); ang.append(p); w.append(1.0)
    return pos,None
def betaM(order,th):
    hi=60/th**2+5; assert build(order,hi,th)[0] is not None
    b=hi
    while True:
        nb=b*0.98
        if build(order,nb,th)[0] is None: lo=nb; break
        b=nb
    hi=b
    for _ in range(70):
        mid=0.5*(lo+hi)
        if build(order,mid,th)[0] is None: lo=mid
        else: hi=mid
    return hi,build(order,lo,th)[1]
out={}
# M1
M1=[]
for th in (np.pi/3,np.pi/2,2*np.pi/3):
    b1=np.cos(th/2)/np.sin(th/2)**2; h=1e-6
    sl=lambda b:(fld(th/2+h,b,[0,th],[1,1])[0]-fld(th/2-h,b,[0,th],[1,1])[0])/(2*h)
    rel=np.logspace(-5,-3,7); dist=[th/2-node(0,b1*(1+x),th,[0,th],[1,1]) for x in rel]
    M1.append(dict(th=th,beta_1=b1,slope_below=sl(b1*(1-1e-6)),slope_above=sl(b1*(1+1e-6)),exponent=float(np.polyfit(np.log(rel),np.log(dist),1)[0])))
out['M1']=M1; print('M1',[(round(x['th'],3),round(x['beta_1'],4),'%.1e'%x['slope_below'],'%.1e'%x['slope_above'],round(x['exponent'],4)) for x in M1])
# M2
def Cm(rho):
    G=lambda x,C:x*np.exp(-C*x*x/2)-rho*(1-x)*np.exp(-C*(1-x)**2/2)
    def mx(C):
        xs=np.linspace(1e-6,0.5-1e-9,4001); v=G(xs,C); i=int(np.argmax(v)); r=minimize_scalar(lambda x:-G(x,C),bounds=(xs[max(i-1,0)],xs[min(i+1,4000)]),method='bounded',options=dict(xatol=1e-15)); return max(-r.fun,v[i])
    return brentq(mx,4.0+1e-9,200,xtol=1e-12)
def bc_single(rho,th):
    ex=lambda b: node(0,b,th,[0,th],[1,rho]) is not None
    hi=200/th**2; lo=1/th**2
    for _ in range(80):
        mid=0.5*(lo+hi)
        if ex(mid): hi=mid
        else: lo=mid
    return hi
M2=[dict(rho=rho,Cm=Cm(rho),bc_th2=bc_single(rho,0.1)*0.01) for rho in (2,5,16)]
for x in M2: x['ratio']=x['bc_th2']/x['Cm']
b1=np.cos(0.05)/np.sin(0.05)**2*0.01; out['M2']=dict(rows=M2,beta1_th2_at_0p1=b1); print('M2',[(x['rho'],round(x['Cm'],4),round(x['ratio'],5)) for x in M2],'beta1 th^2 %.5f'%b1)
# M3, M4
def masked_field(X,P,beta,n_free):
    N=len(X); F=np.zeros_like(X)
    for i in range(N):
        A=np.vstack([P,X[:i+1]]); s=beta*A@X[i]; w=np.exp(s-s.max()); w/=w.sum(); mvec=w@A; F[i]=mvec-(mvec@X[i])*X[i]
    return F
M3=[]
for th in (np.pi/2,2*np.pi/3):
    for name,order in (('alternating',[0,1]*4),('worst',[1]*4+[0]*4)):
        bM,kfail=betaM(order,th); P=np.array([[1,0,0.],[np.cos(th),np.sin(th),0.]]); lab=np.array(order); rec=dict(th=th,order=name,beta_M=bM,fail_token=kfail,fail_label=order[kfail])
        # above
        b=1.05*bM; pos,_=build(order,b,th); rng=np.random.default_rng(20); X0=np.array([P[l] for l in order]); K=rng.standard_normal(X0.shape)*1e-3; K-=(K*X0).sum(1,keepdims=True)*X0; X0=X0+K; X0/=np.linalg.norm(X0,axis=1,keepdims=True)
        rhs=lambda t,y,b=b:(lambda Y:masked_field(Y/np.linalg.norm(Y,axis=1,keepdims=True),P,b,8))(y.reshape(-1,3)).ravel()
        so=solve_ivp(rhs,[0,5000],X0.ravel(),rtol=1e-11,atol=1e-13,method='LSODA'); X=so.y[:,-1].reshape(-1,3); X/=np.linalg.norm(X,axis=1,keepdims=True)
        ang=np.arctan2(X[:,1],X[:,0]); rec['above_max_dev']=float(np.abs(ang-np.array(pos)).max()); rec['above_out_of_plane']=float(np.abs(X[:,2]).max())
        # below
        b=0.97*bM; X0=np.array([P[l] for l in order])
        def far(X): return np.array([np.arccos(np.clip(X[i]@P[order[i]],-1,1)) for i in range(8)])
        rhs=lambda t,y,b=b:(lambda Y:masked_field(Y/np.linalg.norm(Y,axis=1,keepdims=True),P,b,8))(y.reshape(-1,3)).ravel()
        ev=lambda t,y:(far(y.reshape(-1,3)/np.linalg.norm(y.reshape(-1,3),axis=1,keepdims=True)).max()-th/2); ev.terminal=True; ev.direction=1
        so=solve_ivp(rhs,[0,1e7],X0.ravel(),events=ev,rtol=1e-10,atol=1e-12,method='LSODA'); X=so.y[:,-1].reshape(-1,3); X/=np.linalg.norm(X,axis=1,keepdims=True)
        rec['below_first_to_leave']=int(np.argmax(far(X))); rec['below_time']=float(so.t[-1]); rec['below_event']=bool(len(so.t_events[0])>0)
        # M4 passage time of the failing token, in the plane, sequential field
        if kfail>0:
            def T(eps):
                b=bM*(1-eps); ang0=np.array([0.0 if l==0 else th for l in order])
                def r(t,y):
                    o=[]
                    for i in range(8): o.append(fld(y[i],b,[0,th]+list(y[:i]),[1.0]*(2+i))[0])
                    return o
                e=lambda t,y:abs(y[kfail]-ang0[kfail])-th/2; e.terminal=True
                s=solve_ivp(r,[0,1e9],ang0,events=e,rtol=1e-11,atol=1e-13,method='LSODA'); return float(s.t_events[0][0])
            rel=np.logspace(-5,-3,5); Ts=[T(x) for x in rel]; rec['M4_slope']=float(np.polyfit(np.log(rel),np.log(Ts),1)[0]); rec['M4_T']=Ts
        M3.append(rec); print('M3',{k:(round(v,5) if isinstance(v,float) else v) for k,v in rec.items() if k!='M4_T'})
out['M3']=M3; json.dump(out,open('round20_mask_angle.json','w'),indent=1)
