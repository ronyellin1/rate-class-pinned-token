"""Round 8 (24 Dec 2026). THIS HEADER IS COMMITTED BEFORE THE FIRST RUN. Verification of mathematics; V = I, g = 1.
Three limits of the paper turned into statements or tested further.

D - DISCRETE STEPS.  Update x <- (x + eta F(x)) / |x + eta F(x)|, F the right-hand side of the flow. At a state at
   rest F = 0 and F is tangent, so a tilt maps as delta -> (I + eta J) delta with J the Jacobian of the flow.
   On the axis with two opposite labels J has the rates  lam_1 = n/(n+m) - t,  lam_2 = -t m/(n+m),  lam_3 = -t,
   t = tanh(beta).  Prediction: the discrete state is stable iff  beta > beta_c  AND  eta * tanh(beta) < 2;
   the threshold beta_c is unchanged by the step, and above eta = 2 / tanh(beta) the tokens of one cluster overshoot.
   Individual tokens, d = 3, n = 4, m = 1.
   D1 pass: spectral radius of the numerical Jacobian of the map equals max_j |1 + eta lam_j| within 1e-6, for
      eta in {0.5, 1, 1.9, 2.1, 2.5} at beta = 1.5 beta_c and at beta = 0.9 beta_c (10 cases).
   D2 pass: at beta = 1.5 beta_c (eta_crit = 2/tanh(beta) = 2.153): from tilts of size 1e-6 the largest tilt after
      400 steps is below 1e-9 for eta = 1.0, 1.9, 2.1 and above 1e-4 for eta = 2.2, 2.5.

L - THE LEAKING PINNED TOKEN, THE WHOLE TRIP.  Four bodies on the circle: pinned tokens (weight m, mobility eps) and
   free clusters (weight n) at each of two opposite labels, all tilted by phi_0 = 0.01 toward each other.
   (n, m, beta) = (4, 1, 2 beta_c(pi)).  Prediction, written before the run: the pinned tokens drift together
   slowly, carrying their clusters; the angle between the labels falls from pi; the free clusters let go when that
   angle reaches theta* where beta_c(theta*) = beta (the saddle-node of the paper), and then merge on the fast clock.
   L1 pass: the angle between the pinned tokens at the moment a free cluster is 0.3 rad from its pinned token is
      within 3 % of theta* at eps = 1e-4 and within 10 % at eps = 1e-3.
   L2 pass: (time to merge, chord 0.05 between the free clusters) x eps agrees within 10 % between eps = 1e-4 and 1e-3.
   Reported: the same at eps = 1e-2; the time against (1/(eps mu)) ln(1/phi_0), mu of eq. (slowpin).

B - THE BASIN, MORE CONFIGURATIONS.  Random starts, two opposite pinned positions, as in round 4 B2.
   beta_c = (1/2) ln(1 + N/m) for N free tokens and m pinned per label (derived here: the 2x2 determinant of the
   paper with 1 -> m gives (m y - m)(m y - m - N) = 0, y = e^{2 beta}); checked below against the numerical rate.
   Configurations: A (N=48, m=1, d=3), B (N=24, m=2, d=3), C (N=24, m=1, d=8).  beta/beta_c = 0.8, 1.2, 2, 3, 5;
   20 seeds; to t = 1e4.  Outcomes KEEP / CAPTURED / OTHER as in round 4.
   B pass, each configuration: no KEEP at 0.8 beta_c; and the fraction KEEP among settled runs (KEEP + CAPTURED)
      does not fall from 1.2 to 2 to 3 to 5 beta_c.
   Expectation stated, no rule: fewer than half KEEP at 1.2 beta_c and more than half at 3 beta_c; OTHER may appear
   at 5 beta_c in A, where beta is near 10 and distant clusters merge slowly.
Usage: python3 round8_limits.py D | L | BA | BB | BC"""
import numpy as np, json, sys, os
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
PART=sys.argv[1]; fn='round8_limits.json'
def save(key,val):
    out=json.load(open(fn)) if os.path.exists(fn) else {}
    out[key]=val; json.dump(out,open(fn,'w'),indent=1)
def unit(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
def Ftok(X,P,beta):
    A=np.vstack([X,P]); S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
    return M-(M*X).sum(1,keepdims=True)*X
if PART=='D':
    n,m=4,1; bc=0.5*np.log(1+2*n/m); P=np.array([[1.,0,0],[-1.,0,0]]); X0=np.r_[np.tile(P[0],(n,1)),np.tile(P[1],(n,1))]; N=2*n
    T1=np.tile([0.,1,0],(N,1)); T2=np.tile([0.,0,1],(N,1)); step=lambda X,beta,eta: unit(X+eta*Ftok(X,P,beta)); rows=[]
    for fac in (1.5,0.9):
        beta=fac*bc; t=np.tanh(beta); lam=np.array([n/(n+m)-t,-t*m/(n+m),-t])
        for eta in (0.5,1.0,1.9,2.1,2.5):
            J=np.zeros((2*N,2*N)); h=1e-6; proj=lambda Y: np.r_[(Y*T1).sum(1),(Y*T2).sum(1)]
            for q in range(2*N):
                d=np.zeros((N,3)); i=q%N; d[i]=(T1[i] if q<N else T2[i])*h; J[:,q]=(proj(step(unit(X0+d),beta,eta))-proj(step(unit(X0-d),beta,eta)))/(2*h)
            rho=float(np.abs(np.linalg.eigvals(J)).max()); pred=float(np.abs(1+eta*lam).max()); rows.append(dict(beta_over_bc=fac,eta=eta,rho=rho,pred=pred,ok=bool(abs(rho-pred)<1e-6)))
    beta=1.5*bc; sim=[]
    for eta in (1.0,1.9,2.1,2.2,2.5):
        rg=np.random.default_rng(5); K=rg.standard_normal((N,3)); K-=(K*X0).sum(1,keepdims=True)*X0; X=unit(X0+1e-6*K/np.linalg.norm(K,axis=1,keepdims=True))
        for _ in range(400): X=step(X,beta,eta)
        tilt=float(np.linalg.norm(X-X0,axis=1).max()); sim.append(dict(eta=eta,tilt_after_400=tilt,ok=bool(tilt<1e-9 if eta<2.15 else tilt>1e-4)))
    save('D',dict(eta_crit=float(2/np.tanh(beta)),D1=rows,D1_met=bool(all(r['ok'] for r in rows)),D2=sim,D2_met=bool(all(r['ok'] for r in sim))))
    print('D1',all(r['ok'] for r in rows),[(r['beta_over_bc'],r['eta'],round(r['rho'],6),round(r['pred'],6)) for r in rows]); print('D2',[(r['eta'],'%.2e'%r['tilt_after_400'],r['ok']) for r in sim])
if PART=='L':
    sys.argv=['x','none']; exec(open('round4_growth.py').read().split("if PART in('all','1')")[0])
    n,m=4.0,1.0; b0=0.5*np.log(1+2*n/m); beta=2*b0; C,_=Cc(n/m)
    thstar=brentq(lambda th: beta_c(th,n/m,b0-1e-6,2.5*C/th**2+1,500)-beta,1.6,3.1,xtol=1e-6); t=np.tanh(beta); mu=t*(1-t)/(t-n/(n+m)); res=[]
    w=np.array([m,n,m,n])
    def rhs(tt,y,eps):
        o=[]
        for q in y:
            ww=w*np.exp(beta*(np.cos(y-q)-1)); o.append((ww*np.sin(y-q)).sum()/ww.sum())
        o=np.array(o); o[0]*=eps; o[2]*=eps; return o
    for eps in (1e-4,1e-3,1e-2):
        y0=np.array([0.01,0.01,np.pi-0.01,np.pi-0.01])
        e1=lambda tt,y: max(abs(y[1]-y[0]),abs(y[3]-y[2]))-0.3; e1.terminal=False; e1.direction=1
        e2=lambda tt,y: 2*np.sin(abs(y[3]-y[1])/2)-0.05; e2.terminal=True; e2.direction=-1
        so=solve_ivp(lambda tt,y: rhs(tt,y,eps),[0,1e3/eps],y0,events=[e1,e2],rtol=1e-10,atol=1e-12,method='LSODA')
        y1=so.y_events[0][0]; res.append(dict(eps=eps,pin_angle_at_release=float(y1[2]-y1[0]),t_release=float(so.t_events[0][0]),t_merge=float(so.t_events[1][0]),t_merge_times_eps=float(so.t_events[1][0]*eps),
            linear_estimate=float(np.log(1/0.01)/(eps*mu)),pins_at_merge=float(so.y_events[1][0][2]-so.y_events[1][0][0])))
    L1=bool(abs(res[0]['pin_angle_at_release']/thstar-1)<=0.03 and abs(res[1]['pin_angle_at_release']/thstar-1)<=0.10); L2=bool(abs(res[0]['t_merge_times_eps']/res[1]['t_merge_times_eps']-1)<=0.10)
    save('L',dict(beta=beta,theta_star=thstar,mu=float(mu),runs=res,L1_met=L1,L2_met=L2)); print('theta*',thstar,'mu',mu); [print(r) for r in res]; print('L1',L1,'L2',L2)
if PART in('BA','BB','BC'):
    Nf,m,d={'BA':(48,1,3),'BB':(24,2,3),'BC':(24,1,8)}[PART]; bc=0.5*np.log(1+Nf/m); P=np.zeros((2*m,d)); P[:m,0]=1; P[m:,0]=-1; rows=[]
    # numerical check of beta_c for an unequal split: sign of the top rate of the axis Jacobian either side
    def toprate(beta,n1):
        s_=np.r_[np.ones(n1+m),-np.ones(Nf-n1+m)]; W=np.exp(beta*np.outer(s_,s_)); W/=W.sum(1,keepdims=True); q=(W*np.outer(s_,s_)).sum(1); fr=np.r_[np.arange(n1),np.arange(n1+m,n1+m+Nf-n1)]
        return float(np.linalg.eigvals((W-np.diag(q))[np.ix_(fr,fr)]).real.max())
    chk=[(n1,toprate(bc*0.999,n1)>0,toprate(bc*1.001,n1)<0) for n1 in (Nf//2,Nf//4,3)]
    def run(X0,beta,T):
        so=solve_ivp(lambda t,y:Ftok(unit(y.reshape(-1,d)),P,beta).ravel(),[0,T],X0.ravel(),rtol=1e-8,atol=1e-10,method='LSODA'); return unit(so.y[:,-1].reshape(-1,d))
    for fac in (0.8,1.2,2.0,3.0,5.0):
        cnt={'KEEP':0,'CAPTURED':0,'OTHER':0}; sp=[]
        for seed in range(20):
            rg=np.random.default_rng(2000+seed); X=run(unit(rg.standard_normal((Nf,d))),fac*bc,1e4)
            D0=np.linalg.norm(X-P[0],axis=1); D1=np.linalg.norm(X-P[-1],axis=1); k0=int((D0<0.05).sum()); k1=int((D1<0.05).sum())
            if k0+k1==Nf and k0>0 and k1>0: cnt['KEEP']+=1
            elif k0==Nf or k1==Nf: cnt['CAPTURED']+=1
            else: cnt['OTHER']+=1
            sp.append([k0,k1])
        rows.append(dict(beta_over_beta_c=fac,counts=cnt,tokens_on_pins=sp)); print(PART,fac,cnt,flush=True)
    fr=[r['counts']['KEEP']/max(1,r['counts']['KEEP']+r['counts']['CAPTURED']) for r in rows[1:]]
    save(PART,dict(N=Nf,m=m,d=d,beta_c=float(bc),beta_c_check=chk,rows=rows,keep_fraction_settled=fr,met=bool(rows[0]['counts']['KEEP']==0 and all(a<=b+1e-12 for a,b in zip(fr,fr[1:])) and all(c[1] and c[2] for c in chk))))
    print(PART,'check',chk,'fractions',fr)
