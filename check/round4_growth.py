"""Round 4 (cluster-lifetime paper, 22 Dec 2026): all angles, more ghost dynamics, the basin.
THIS HEADER IS COMMITTED BEFORE THE FIRST RUN. Verification of mathematics (formula against the reduced or
token flow of the same equation); not a measurement. Circle unless said; V = I; g = 1; r = n/m.
f(phi; beta, theta) = symmetric reduced field on cluster 1 (pins at 0 and theta, clusters at phi and theta-phi),
positive toward the other label. beta_c(theta) = the beta at which min over 0<phi<theta/2 of f crosses zero.

PART 1 - ALL ANGLES
 A1 Close labels, next order. Expanding to one more order in theta^2:
      beta_c theta^2 = C_c + C_1 theta^2 + O(theta^4),  C_1 = -G_1(x*; C_c) / dG/dC(x*; C_c),
      G_1(x;C) = sum over the three terms of G of  term * (C a^4/24 - a^2/6),  a = x, 1-2x, 1-x.
    Pass: C_1 within 5 % of the measured slope (beta_c theta^2 - C_c)/theta^2 at theta = 0.2, for r = 4 and 15.
 A2 Pass: the two-term law within 0.5 % of beta_c theta^2 at theta = 0.5 and 1.0, and within 2 % at pi/2 (r = 4, 15).
 A3 Near opposite labels (eps = pi - theta): the pitchfork at eps = 0 is broken; with f ~ h eps + lam' (beta-beta_0) phi
    + c3 phi^3 (h = df/d eps, lam' = d2f/dphi dbeta, c3 = (1/6) d3f/dphi3, all at phi = 0, beta_0 = beta_c(pi)):
      beta_c(pi - eps) - beta_0 = K eps^(2/3),  K = (27 h^2 c3 / 4)^(1/3) / |lam'|.
    Pass: log-log slope of (beta_c - beta_0) against eps over eps in [1e-4, 1e-2] within 0.667 +- 0.05, and
    (beta_c - beta_0)/(K eps^(2/3)) within 10 % of 1 at eps = 0.01; r = 4 and 15.
 Reported, no rule: beta_c on a grid of 60 angles for r = 1, 4, 15 (the figure).

PART 2 - GHOST
 G1 Prefactor. At the fold (phi_f, beta_c): a = -df/dbeta, b = (1/2) d2f/dphi2. Prediction for the passage time
    from the pin to 0.9 theta/2:  T sqrt(a b (beta_c - beta)) / pi -> 1.
    Pass: within 3 % at (beta_c - beta)/beta_c = 1e-5, for theta = 2pi/3 and pi/2, r = 4 and 15. Reported at 1e-3.
 G2 Reported, no rule: T at relative distance 1e-3 below beta_c, theta = pi/2, r = 1, 2, 4, 8, 15, 31.
 G3 Three labels in general position (pins at 0, 100, 220 degrees; n = 4 free and m = 1 pinned on each), reduced
    planar flow of the three free clusters. beta_c = where the node near the pins ceases to exist (continuation +
    bisection). Pass: at beta_c the smallest |eigenvalue| of the node's Jacobian tends to zero (below 1e-3 at
    1e-6 relative above beta_c), and the time for any cluster to move 0.4 rad from its pin, started at the pins,
    scales with slope -0.50 +- 0.05 over (beta_c - beta)/beta_c in [1e-5, 1e-3].

PART 3 - BASIN (individual tokens, d = 3, n = 4 free and m = 1 pinned per label)
 B1 Every free token kicked by a random tangent vector of size a; integrate to t = 3000; "returned" = the tokens
    nearest each pin are the original ones and each group lies within chord 0.05. Largest a in
    {0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2} with 5/5 seeds returning, at beta/beta_c = 1.05, 1.2, 1.5, 2, 3, for
    opposite labels and for labels at 2pi/3. Pass: non-decreasing in beta/beta_c in both cases.
 B2 Random start: 24 free tokens uniform on S^2, two opposite pinned tokens (m = 1 each); beta_c = 0.5 ln 25 by the
    unequal-cluster formula. beta/beta_c = 0.8, 1.2, 2, 3, 5; 20 seeds each; to t = 1e4. Outcome: KEEP (both pins
    hold tokens, every token within chord 0.05 of a pin), CAPTURED (all within 0.05 of one pin), OTHER.
    Pass: at 0.8 beta_c no KEEP outcome in 20. No rule above beta_c. STATED BEFORE THE RUN: at large beta I expect
    OTHER to appear - free clusters away from both pins that have not merged by t = 1e4."""
import numpy as np, json
from scipy.optimize import brentq, minimize_scalar, fsolve
from scipy.integrate import quad, solve_ivp
import sys,os
PART=sys.argv[1] if len(sys.argv)>1 else 'all'
out=json.load(open('round4_growth.json')) if os.path.exists('round4_growth.json') else {}
def f(phi,beta,th,r):
    a=np.array([0.0,phi,th-phi,th]); w=np.array([1.0,r,r,1.0])*np.exp(beta*(np.cos(a-phi)-1)); return (w*np.sin(a-phi)).sum()/w.sum()
def fvec(ps,beta,th,r):   # same field, evaluated on an array of phi (speed only; added after registration, before any result)
    a=np.array([0.0,0.0,th,th])[None,:]+np.array([0.0,1.0,-1.0,0.0])[None,:]*ps[:,None]; d=a-ps[:,None]
    w=np.array([1.0,r,r,1.0])[None,:]*np.exp(beta*(np.cos(d)-1)); return (w*np.sin(d)).sum(1)/w.sum(1)
def fmin(beta,th,r,full=False):
    ps=np.linspace(1e-9,th/2*0.98,3001); v=fvec(ps,beta,th,r); i=int(np.argmin(v))
    res=minimize_scalar(lambda p:f(p,beta,th,r),bounds=(ps[max(i-1,0)],ps[min(i+1,len(ps)-1)]),method='bounded',options=dict(xatol=1e-15))
    return (res.fun,res.x) if full else res.fun
def beta_c(th,r,lo,hi,npts=400):
    bs=np.linspace(lo,hi,min(npts,120)); v=[fmin(b,th,r) for b in bs]; i=max(k for k in range(len(bs)-1) if v[k]>0>=v[k+1])
    return brentq(lambda b:fmin(b,th,r),bs[i],bs[i+1],xtol=1e-13)
def G(x,C,r): return x*np.exp(-C*x*x/2)-r*(1-2*x)*np.exp(-C*(1-2*x)**2/2)-(1-x)*np.exp(-C*(1-x)**2/2)
def G1(x,C,r):
    t=lambda a,c: c*a*np.exp(-C*a*a/2)*(C*a**4/24-a*a/6)
    return t(x,1)-t(1-2*x,r)-t(1-x,1)
def dGdC(x,C,r): return -x**3/2*np.exp(-C*x*x/2)+r*(1-2*x)**3/2*np.exp(-C*(1-2*x)**2/2)+(1-x)**3/2*np.exp(-C*(1-x)**2/2)
def maxG(C,r,full=False):
    xs=np.linspace(1e-6,0.5-1e-6,4001); i=int(np.argmax(G(xs,C,r)))
    res=minimize_scalar(lambda x:-G(x,C,r),bounds=(xs[max(i-1,0)],xs[min(i+1,len(xs)-1)]),method='bounded',options=dict(xatol=1e-14))
    return (-res.fun,res.x) if full else -res.fun
def Cc(r):
    Cs=np.linspace(0.5,80,800); v=[maxG(C,r) for C in Cs]; i=min(k for k in range(len(Cs)-1) if v[k]<0<=v[k+1])
    C=brentq(lambda C:maxG(C,r),Cs[i],Cs[i+1],xtol=1e-13); return C,maxG(C,r,True)[1]
if PART in('all','1'):
    # ================= PART 1
    P1={}
    for r in (4.0,15.0):
        C,xs=Cc(r); C1=-G1(xs,C,r)/dGdC(xs,C,r); rows=[]
        for th in (0.2,0.5,1.0,np.pi/2,2*np.pi/3):
            bc=beta_c(th,r,0.3*C/th**2,2.2*C/th**2); two=C+C1*th*th
            rows.append(dict(theta=th,beta_c=bc,beta_c_theta2=bc*th*th,two_term=two,rel_err_two_term=abs(two-bc*th*th)/(bc*th*th),rel_err_one_term=abs(C-bc*th*th)/(bc*th*th)))
        slope02=(rows[0]['beta_c_theta2']-C)/0.04
        b0=0.5*np.log(1+2*r); d=1e-5; ff=lambda p,b,t: f(p,b,t,r)
        h=-(ff(0.0,b0,np.pi+d)-ff(0.0,b0,np.pi-d))/(2*d)
        lamp=((ff(d,b0+d,np.pi)-ff(-d,b0+d,np.pi))-(ff(d,b0-d,np.pi)-ff(-d,b0-d,np.pi)))/(4*d*d)
        e=2e-3; c3=(ff(2*e,b0,np.pi)-2*ff(e,b0,np.pi)+2*ff(-e,b0,np.pi)-ff(-2*e,b0,np.pi))/(2*e**3)/6
        K=(27*h*h*c3/4)**(1/3)/abs(lamp); eps=np.logspace(-4,-2,7); dl=[]
        for ep in eps: dl.append(beta_c(np.pi-ep,r,b0-1e-6,b0+max(4*K*ep**(2/3),1e-3),300)-b0)
        sl=float(np.polyfit(np.log(eps),np.log(dl),1)[0]); ratio=[float(x/(K*ep**(2/3))) for x,ep in zip(dl,eps)]
        P1[str(int(r))]=dict(C_c=C,x_star=xs,C_1=C1,measured_slope_theta02=slope02,A1_rel=abs(C1-slope02)/abs(slope02),rows=rows,
            beta_0=b0,h=h,lam_prime=lamp,c3=c3,K=K,eps=eps.tolist(),delta_beta=dl,ratio_to_K_law=ratio,A3_slope=sl)
        P1[str(int(r))]['A1_met']=bool(P1[str(int(r))]['A1_rel']<=0.05)
        P1[str(int(r))]['A2_met']=bool(rows[1]['rel_err_two_term']<=0.005 and rows[2]['rel_err_two_term']<=0.005 and rows[3]['rel_err_two_term']<=0.02)
        P1[str(int(r))]['A3_met']=bool(abs(sl-2/3)<=0.05 and abs(ratio[-1]-1)<=0.10)
    curve={}
    for r in (1.0,4.0,15.0):
        C,_=Cc(r); b0=0.5*np.log(1+2*r); ths=np.linspace(0.15,np.pi-0.02,60); bcs=[]
        for th in ths: bcs.append(beta_c(th,r,b0-1e-6,2.5*C/th**2+1,500))
        curve[str(int(r))]=dict(theta=ths.tolist(),beta_c=bcs,C_c=C,beta_0=b0)
    P1['curve']=curve; out['PART1']=P1; json.dump(out,open('round4_growth.json','w'),indent=1)
    print('PART1',{k:{a:P1[k][a] for a in ('C_c','C_1','measured_slope_theta02','A1_met','A2_met','K','A3_slope','A3_met')} for k in ('4','15')})
    for k in ('4','15'): print(' ',k,[(round(x['theta'],3),round(x['rel_err_one_term'],4),round(x['rel_err_two_term'],5)) for x in P1[k]['rows']],[round(x,3) for x in P1[k]['ratio_to_K_law']])
if PART in('all','2'):
    # ================= PART 2
    P2={'G1':[], 'G2':[]}
    def fold(th,r):
        C,_=Cc(r); bc=beta_c(th,r,0.5*np.log(1+2*r)-1e-6,2.5*C/th**2+1,500); pf=fmin(bc,th,r,True)[1]; d=1e-5
        a=-(f(pf,bc+d,th,r)-f(pf,bc-d,th,r))/(2*d); e=1e-4; b=0.5*(f(pf+e,bc,th,r)-2*f(pf,bc,th,r)+f(pf-e,bc,th,r))/e**2
        return bc,pf,a,b
    def T_pass(beta,th,r):
        pm=fmin(beta,th,r,True)[1]; return quad(lambda p:1/f(p,beta,th,r),0,0.9*th/2,points=[pm],limit=600,epsabs=0,epsrel=1e-10)[0]
    for th,name in ((2*np.pi/3,'2pi/3'),(np.pi/2,'pi/2')):
        for r in (4.0,15.0):
            bc,pf,a,b=fold(th,r); row=dict(theta=name,r=r,beta_c=bc,phi_fold=pf,a=a,b=b)
            for rel in (1e-5,1e-3):
                T=T_pass(bc*(1-rel),th,r); row[f'T_{rel:g}']=T; row[f'ratio_{rel:g}']=T*np.sqrt(a*b*bc*rel)/np.pi
            row['met']=bool(abs(row['ratio_1e-05']-1)<=0.03); P2['G1'].append(row)
    for r in (1.0,2.0,4.0,8.0,15.0,31.0):
        th=np.pi/2; bc,pf,a,b=fold(th,r); T=T_pass(bc*(1-1e-3),th,r)
        P2['G2'].append(dict(r=r,beta_c=bc,phi_fold=pf,T_1e3=T,leading=np.pi/np.sqrt(a*b*bc*1e-3)))
    # G3 three labels in general position
    pins=np.radians([0.0,100.0,220.0]); n3=4.0
    def F3(psi,beta):
        a=np.r_[psi,pins]; w0=np.r_[n3*np.ones(3),np.ones(3)]; o=[]
        for q in psi:
            w=w0*np.exp(beta*(np.cos(a-q)-1)); o.append((w*np.sin(a-q)).sum()/w.sum())
        return np.array(o)
    def node(beta,guess):
        s,info,ier,_=fsolve(lambda p:F3(p,beta),guess,full_output=True,xtol=1e-14)
        if np.abs(F3(s,beta)).max()>1e-10 or np.abs(s-pins).max()>0.6: return None,None   # fsolve's own flag dropped: it reported failure at a converged root (residual 1e-15) at large beta; fixed before any G3 result
        J=np.array([(F3(s+1e-6*np.eye(3)[k],beta)-F3(s-1e-6*np.eye(3)[k],beta))/2e-6 for k in range(3)]).T
        ev=np.linalg.eigvals(J).real
        return (s,ev) if ev.max()<0 else (None,None)
    b=12.0; s,ev=node(b,pins.copy()); lo=None
    while True:
        nb=b*0.97; s2,ev2=node(nb,s)
        if s2 is None: lo=nb; break
        b,s,ev=nb,s2,ev2
    hi=b
    for _ in range(60):
        mid=0.5*(lo+hi); s2,ev2=node(mid,s)
        if s2 is None: lo=mid
        else: hi,s,ev=mid,s2,ev2
    bc3=hi; s6,ev6=node(bc3*(1+1e-6),s)
    def T3(beta):
        evn=lambda t,y: np.abs(y-pins).max()-0.4; evn.terminal=True
        so=solve_ivp(lambda t,y:F3(y,beta),[0,1e9],pins.copy(),events=evn,rtol=1e-11,atol=1e-13,method='LSODA'); return float(so.t_events[0][0])
    rel=np.logspace(-5,-3,7); Ts=[T3(bc3*(1-x)) for x in rel]; sl3=float(np.polyfit(np.log(rel),np.log(Ts),1)[0])
    P2['G3']=dict(beta_c=bc3,node_at_threshold_deg=np.degrees(s).tolist(),min_abs_eig_just_above=float(np.abs(ev6).min()) if ev6 is not None else None,
        rel=rel.tolist(),T=Ts,slope=sl3,met=bool(ev6 is not None and np.abs(ev6).min()<1e-3 and abs(sl3+0.5)<=0.05))
    out['PART2']=P2; json.dump(out,open('round4_growth.json','w'),indent=1)
    print('PART2 G1',[(x['theta'],x['r'],round(x['ratio_1e-05'],4),round(x['ratio_0.001'],3),x['met']) for x in P2['G1']])
    print('      G2',[(x['r'],round(x['beta_c'],3),round(x['T_1e3']),round(x['leading'])) for x in P2['G2']]); print('      G3',{k:v for k,v in P2['G3'].items() if k not in('rel','T')})
if PART in('all','3'):
    # ================= PART 3
    def unit(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
    def Ftok(X,P,beta):
        A=np.vstack([X,P]); S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
        return M-(M*X).sum(1,keepdims=True)*X
    def run(X0,P,beta,T):
        so=solve_ivp(lambda t,y:Ftok(unit(y.reshape(-1,3)),P,beta).ravel(),[0,T],X0.ravel(),rtol=1e-8,atol=1e-10,method='LSODA'); return unit(so.y[:,-1].reshape(-1,3))
    P3={'B1':{}, 'B2':[]}; n=4; kicks=(0.02,0.05,0.1,0.2,0.3,0.5,0.8,1.2)
    for name,th,bc in (('opposite',np.pi,0.5*np.log(1+2*4.0)),('2pi/3',2*np.pi/3,beta_c(2*np.pi/3,4.0,1.0,8.0,500))):
        P=np.array([[1.,0,0],[np.cos(th),np.sin(th),0]]); own=np.r_[np.tile(P[0],(n,1)),np.tile(P[1],(n,1))]; res={}
        for fac in (1.05,1.2,1.5,2.0,3.0):
            best=0.0
            for a in kicks:
                ok=True
                for seed in range(5):
                    rg=np.random.default_rng(900+seed); Kk=rg.standard_normal((2*n,3)); Kk-=(Kk*own).sum(1,keepdims=True)*own; Kk=a*Kk/np.linalg.norm(Kk,axis=1,keepdims=True)
                    X=run(unit(own+Kk),P,fac*bc,3000.0); near=np.argmin(np.linalg.norm(X[:,None]-P[None],axis=2),axis=1)
                    good=(near[:n]==0).all() and (near[n:]==1).all() and max(np.linalg.norm(X[:n]-X[:n].mean(0),axis=1).max(),np.linalg.norm(X[n:]-X[n:].mean(0),axis=1).max())<0.05
                    if not good: ok=False; break
                if ok: best=a
                else: break
            res[str(fac)]=best
        v=list(res.values()); P3['B1'][name]=dict(beta_c=bc,largest_kick=res,met=bool(all(x<=y for x,y in zip(v,v[1:]))))
    P=np.array([[1.,0,0],[-1.,0,0]]); bcN=0.5*np.log(25.0)
    for fac in (0.8,1.2,2.0,3.0,5.0):
        cnt={'KEEP':0,'CAPTURED':0,'OTHER':0}; splits=[]
        for seed in range(20):
            rg=np.random.default_rng(2000+seed); X=run(unit(rg.standard_normal((24,3))),P,fac*bcN,1e4)
            D=np.linalg.norm(X[:,None]-P[None],axis=2); onpin=D.min(1)<0.05; k0=int((D[:,0]<0.05).sum()); k1=int((D[:,1]<0.05).sum())
            if onpin.all() and k0>0 and k1>0: cnt['KEEP']+=1
            elif k0==24 or k1==24: cnt['CAPTURED']+=1
            else: cnt['OTHER']+=1
            splits.append([k0,k1])
        P3['B2'].append(dict(beta_over_beta_c=fac,beta=fac*bcN,counts=cnt,tokens_on_pins=splits))
    P3['B2_met']=bool(P3['B2'][0]['counts']['KEEP']==0)
    out['PART3']=P3; json.dump(out,open('round4_growth.json','w'),indent=1)
    print('PART3 B1',{k:(v['largest_kick'],v['met']) for k,v in P3['B1'].items()}); print('      B2',[(x['beta_over_beta_c'],x['counts']) for x in P3['B2']],P3['B2_met'])
