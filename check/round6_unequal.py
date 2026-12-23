"""Round 6 (23 Dec 2026). THIS HEADER IS COMMITTED BEFORE THE FIRST RUN. Verification of mathematics; V = I, g = 1.
UNEQUAL FREE COUNTS ON TWO LABELS AT AN ANGLE.  Until now the ghost, the close-label law, the 2/3 law and the
all-angles curve were all for the same n on both labels (symmetric reduced field). Here: pins at 0 and theta, one
pinned token each, n1 free tokens at phi1 from label 1 and n2 at phi2 from label 2; planar reduced flow in
(phi1, phi2); beta_c = where the label-keeping node ceases to exist (continuation in beta + bisection).
Cases (n1, n2) = (4, 12) and (2, 16); theta = pi/2 and 2pi/3.
 U1 it is a saddle-node: the smallest |eigenvalue| of the node's 2x2 Jacobian is below 2e-3 at a relative distance
    1e-6 above beta_c and falls as the square root (ratio of its values at 1e-4 and 1e-6 within 10 +- 1.5).
 U2 the ghost: time from the labels until either cluster is 0.4 rad from its label, slope -0.50 +- 0.05 against
    (beta_c - beta)/beta_c over [1e-5, 1e-3].
 U3 my expectation, stated to be tested: beta_c(n1, n2) lies between the equal-count values beta_c(n1, n1) and
    beta_c(n2, n2).  Reported with where it lies; which cluster moves more at the fold is reported, no rule.
 U4 close labels, (4, 12): beta_c theta^2 at theta = 0.2 and 0.1 agree within 1 % (a scaling law still holds).
 U5 near opposite labels, (4, 12): beta_c(pi - chi) - (1/2) ln(N + 1), N = 16, has log-log slope 0.667 +- 0.05
    over chi in [1e-4, 1e-2].
 U6 full token Jacobian in d = 3, (4, 12), theta = pi/2 and 2.5, at 1.001 beta_c: every eigenvalue negative and the
    largest equal to the largest eigenvalue of the reduced 2x2 Jacobian within 1e-5 + 1e-3 |value|.
Pass: each of U1, U2, U4, U5, U6 in every case listed. U3 is an expectation and is reported met or not met."""
import numpy as np, json, sys
from scipy.optimize import fsolve
from scipy.integrate import solve_ivp
sys.argv=['x','none']; exec(open('round4_growth.py').read().split("if PART in('all','1')")[0])
def F2(p,beta,th,n1,n2):
    a=np.array([p[0],th-p[1],0.0,th]); w0=np.array([n1,n2,1.0,1.0]); o=[]
    for q,sg in ((a[0],1.0),(a[1],-1.0)):
        w=w0*np.exp(beta*(np.cos(a-q)-1)); o.append(sg*(w*np.sin(a-q)).sum()/w.sum())
    return np.array(o)
def J2(p,beta,th,n1,n2,e=1e-6):
    return np.array([(F2(p+e*np.eye(2)[k],beta,th,n1,n2)-F2(p-e*np.eye(2)[k],beta,th,n1,n2))/(2*e) for k in range(2)]).T
def node(beta,guess,th,n1,n2):
    s=fsolve(lambda p:F2(p,beta,th,n1,n2),guess,xtol=1e-14)
    if np.abs(F2(s,beta,th,n1,n2)).max()>1e-10 or s.min()<-1e-6 or s.max()>th/2: return None,None
    ev=np.linalg.eigvals(J2(s,beta,th,n1,n2)).real
    return (s,ev) if ev.max()<0 else (None,None)
def find_bc(th,n1,n2,start):
    b=start; s,ev=node(b,np.zeros(2),th,n1,n2); assert s is not None,'no node at start'
    while True:
        nb=b*0.995; s2,ev2=node(nb,s,th,n1,n2)
        if s2 is None: lo=nb; break
        b,s,ev=nb,s2,ev2
    hi=b
    for _ in range(70):
        mid=0.5*(lo+hi); s2,ev2=node(mid,s,th,n1,n2)
        if s2 is None: lo=mid
        else: hi,s=mid,s2
    return hi,s
def eq_bc(th,n): C,_=Cc(float(n)); return beta_c(th,float(n),0.5*np.log(1+2*n)-1e-6,2.5*C/th**2+1,500)
out={'cases':[]}
for n1,n2 in ((4,12),(2,16)):
    for th,name in ((np.pi/2,'pi/2'),(2*np.pi/3,'2pi/3')):
        b_small,b_big=eq_bc(th,min(n1,n2)),eq_bc(th,max(n1,n2)); bc,s=find_bc(th,n1,n2,2.0*b_big)
        e6=np.abs(node(bc*(1+1e-6),s,th,n1,n2)[1]).min(); e4=np.abs(node(bc*(1+1e-4),s,th,n1,n2)[1]).min()
        def T(beta):
            ev=lambda t,y: max(y)-0.4; ev.terminal=True
            return float(solve_ivp(lambda t,y:F2(y,beta,th,n1,n2),[0,1e9],[0.0,0.0],events=ev,rtol=1e-11,atol=1e-13,method='LSODA').t_events[0][0])
        rel=np.logspace(-5,-3,7); Ts=[T(bc*(1-x)) for x in rel]; sl=float(np.polyfit(np.log(rel),np.log(Ts),1)[0])
        row=dict(n1=n1,n2=n2,theta=name,beta_c=bc,beta_c_equal_small=b_small,beta_c_equal_big=b_big,position_between=float((bc-b_small)/(b_big-b_small)),
            node_at_fold=s.tolist(),eig_1e6=float(e6),eig_1e4=float(e4),eig_ratio=float(e4/e6),T=Ts,slope=sl)
        row['U1']=bool(e6<2e-3 and abs(e4/e6-10)<=1.5); row['U2']=bool(abs(sl+0.5)<=0.05); row['U3']=bool(min(b_small,b_big)<=bc<=max(b_small,b_big)); out['cases'].append(row)
        print(n1,n2,name,'bc=%.4f between %.4f and %.4f (%.2f)'%(bc,b_small,b_big,row['position_between']),'node',np.round(s,4),'eig %.2e ratio %.2f slope %.3f'%(e6,e4/e6,sl),row['U1'],row['U2'],row['U3'])
n1,n2=4,12; v=[]
for th in (0.2,0.1):
    C,_=Cc(float(n2)); bc,s=find_bc(th,n1,n2,2.0*(C/th**2)); v.append(bc*th*th)
out['U4']=dict(beta_c_theta2=v,rel_diff=abs(v[0]-v[1])/v[1],met=bool(abs(v[0]-v[1])/v[1]<=0.01)); print('U4',out['U4'])
b0=0.5*np.log(n1+n2+1); chis=np.logspace(-4,-2,7); dl=[]
for chi in chis: dl.append(find_bc(np.pi-chi,n1,n2,b0*1.5)[0]-b0)
sl=float(np.polyfit(np.log(chis),np.log(dl),1)[0]); out['U5']=dict(beta_0=b0,chi=chis.tolist(),delta=dl,slope=sl,met=bool(min(dl)>0 and abs(sl-2/3)<=0.05)); print('U5',sl,dl[0],dl[-1],out['U5']['met'])
def unit(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
def Ftok(X,P,beta):
    A=np.vstack([X,P]); S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
    return M-(M*X).sum(1,keepdims=True)*X
rows=[]
for th in (np.pi/2,2.5):
    bc,_=find_bc(th,n1,n2,2.0*eq_bc(th,n2)); beta=bc*1.001; s,ev=node(beta,_,th,n1,n2); red=float(ev.max())
    ang=np.r_[np.full(n1,s[0]),np.full(n2,th-s[1])]; N=n1+n2; X=np.c_[np.cos(ang),np.sin(ang),np.zeros(N)]; P=np.array([[1.,0,0],[np.cos(th),np.sin(th),0]])
    T1=np.c_[-np.sin(ang),np.cos(ang),np.zeros(N)]; T2=np.tile([0.,0,1],(N,1)); J=np.zeros((2*N,2*N)); hh=1e-6
    proj=lambda Fv: np.r_[(Fv*T1).sum(1),(Fv*T2).sum(1)]
    for q in range(2*N):
        d=np.zeros((N,3)); i=q%N; d[i]=(T1[i] if q<N else T2[i])*hh; J[:,q]=(proj(Ftok(unit(X+d),P,beta))-proj(Ftok(unit(X-d),P,beta)))/(2*hh)
    e=np.sort(np.linalg.eigvals(J).real)[::-1]; rows.append(dict(theta=float(th),beta_c=bc,top=float(e[0]),reduced_top=red,second=float(e[1]),ok=bool(e[0]<0 and abs(e[0]-red)<=1e-5+1e-3*abs(red))))
out['U6']=dict(rows=rows,met=bool(all(x['ok'] for x in rows))); print('U6',rows)
out['met']={k:bool(all(c[k] for c in out['cases'])) for k in ('U1','U2','U3')}; out['met'].update(U4=out['U4']['met'],U5=out['U5']['met'],U6=out['U6']['met']); print(out['met'])
json.dump(out,open('round6_unequal.json','w'),indent=1)
