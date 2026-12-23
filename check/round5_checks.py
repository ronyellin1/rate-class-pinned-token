"""Round 5 (23 Dec 2026). THIS HEADER IS COMMITTED BEFORE THE FIRST RUN. Verification of mathematics; V = I, g = 1.

J1 - IS THE THRESHOLD THE TRUE ONE AT EVERY ANGLE.  beta_c(theta) of the paper is the fold of ONE mode (both
   clusters moving toward each other in the plane of the labels). Here the node is built with individual tokens in
   d = 3 (n free tokens at angle phi*, n at theta - phi*, one pinned token at 0 and at theta; phi* = the stable
   zero of the reduced field) at beta = beta_c (1 + 1e-3), and the full Jacobian on the tangent space (4n modes) is
   taken by central differences.  Angles: 0.3, 0.6, 1.0, pi/2, 2.0, 2.5, 3.0, pi - 0.05, pi - 0.01;  n = 4 and 15.
   Prediction: (i) every eigenvalue has negative real part; (ii) the largest equals d f / d phi at phi* (the
   reduced, symmetric, in-plane mode) within 1e-5 + 1e-3 |value|.
   Pass: (i) and (ii) in all 18 cases.  Reported, no rule: the second-largest eigenvalue and whether its
   eigenvector is out of the plane; near pi the argument  lam_out ~ lam + c3 phi^2,  lam_in ~ lam + 3 c3 phi^2
   says the out-of-plane mode is the runner-up and stays negative.

J2 - THE SLOW PINNED TOKEN.  Pinned tokens obey the same equation with mobility eps.  Two clocks: free tilts u
   relax at rate |lam| = tanh(beta) - n/(n+m); slaved, u = -A^{-1}B p; then dp/dt = eps (D - C A^{-1} B) p.
   Derived before the run, for the mode in which the two poles are displaced by the same vector:
        rate = eps * mu,   mu = tanh(beta) (1 - tanh(beta)) / ( tanh(beta) - n/(n+m) ).
   Cases (n, m, beta/beta_c): (15,1,1.5), (4,1,2), (8,2,1.5), (15,3,3).
   Pass: top eigenvalue of the full axis Jacobian divided by eps within 1 % of mu at eps = 1e-5 and within 6 % at
   eps = 1e-3, in all four cases; and mu equals the top eigenvalue of D - C A^{-1} B within 1e-9.
   Reported, no rule: rate/eps at eps = 1e-2 and 1e-1 (the next order).

J3 - h AND lam' OF THE 2/3 LAW, derived on paper 23 Dec:  h = 1/(e^{2 beta_0}+1) = 1/(2(r+1)),
   lam' = -sech^2(beta_0) = -(2r+1)/(r+1)^2.  Pass: equal to the finite-difference values stored in
   round4_growth.json within 1e-7, r = 4 and 15."""
import numpy as np, json, sys
sys.argv=['x','none']; exec(open('round4_growth.py').read().split("if PART in('all','1')")[0]); out={}
from scipy.optimize import brentq
def unit(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
def Ftok(X,P,beta):
    A=np.vstack([X,P]); S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
    return M-(M*X).sum(1,keepdims=True)*X
rows=[]
for n in (4,15):
    r=float(n); C,_=Cc(r); b0=0.5*np.log(1+2*r)
    for th in (0.3,0.6,1.0,np.pi/2,2.0,2.5,3.0,np.pi-0.05,np.pi-0.01):
        bc=beta_c(th,r,b0-1e-6,2.5*C/th**2+1,500); beta=bc*(1+1e-3)
        pm=fmin(beta,th,r,True)[1]; ps=np.linspace(1e-12,pm,4001); v=fvec(ps,beta,th,r); k=max(i for i in range(len(ps)-1) if v[i]<0<=v[i+1] or v[i]<=0<v[i+1]) if False else None
        # stable zero = the first zero met from the pin side (f<0 just beyond the pin means pulled back? sign checked by slope below)
        sgn=np.sign(v); idx=[i for i in range(len(ps)-1) if sgn[i]!=sgn[i+1]]
        ph=brentq(lambda p:f(p,beta,th,r),ps[idx[0]],ps[idx[0]+1],xtol=1e-15); e=1e-6; fp=(f(ph+e,beta,th,r)-f(ph-e,beta,th,r))/(2*e)
        ang=np.r_[np.full(n,ph),np.full(n,th-ph)]; X=np.c_[np.cos(ang),np.sin(ang),np.zeros(2*n)]; P=np.array([[1.,0,0],[np.cos(th),np.sin(th),0]])
        T1=np.c_[-np.sin(ang),np.cos(ang),np.zeros(2*n)]; T2=np.tile([0.,0,1],(2*n,1)); N=2*n; J=np.zeros((2*N,2*N)); hh=1e-6
        def proj(F): return np.r_[(F*T1).sum(1),(F*T2).sum(1)]
        for q in range(2*N):
            d=np.zeros((N,3)); i=q%N; d[i]=(T1[i] if q<N else T2[i])*hh
            J[:,q]=(proj(Ftok(unit(X+d),P,beta))-proj(Ftok(unit(X-d),P,beta)))/(2*hh)
        ev,vec=np.linalg.eig(J); o=np.argsort(-ev.real); top=ev[o[0]].real; sec=ev[o[1]].real; v2=vec[:,o[1]].real; outfrac=float((v2[N:]**2).sum()/(v2**2).sum())
        res=float(np.abs(Ftok(X,P,beta)).max())
        rows.append(dict(n=n,theta=float(th),beta_c=bc,phi_star=ph,rest_residual=res,top=top,reduced_slope=fp,second=sec,second_out_of_plane_fraction=outfrac,
            ok=bool(ev.real.max()<0 and abs(top-fp)<=1e-5+1e-3*abs(fp))))
out['J1']=dict(rows=rows,met=bool(all(x['ok'] for x in rows)))
print('J1',out['J1']['met']); [print('  ',x['n'],round(x['theta'],3),'%.3e %.3e %.3e out=%.2f res=%.1e'%(x['top'],x['reduced_slope'],x['second'],x['second_out_of_plane_fraction'],x['rest_residual']),x['ok']) for x in rows]
rows=[]
for n,m,fac in ((15,1,1.5),(4,1,2.0),(8,2,1.5),(15,3,3.0)):
    bc=0.5*np.log(1+2*n/m); beta=fac*bc; t=np.tanh(beta); mu=t*(1-t)/(t-n/(n+m)); Nn=2*(n+m); s_=np.r_[np.ones(n+m),-np.ones(n+m)]
    W=np.exp(beta*np.outer(s_,s_)); W/=W.sum(1,keepdims=True); c=(W*np.outer(s_,s_)).sum(1); J0=W-np.diag(c)
    pin=np.r_[np.arange(n,n+m),np.arange(n+m+n,Nn)]; fr=np.setdiff1d(np.arange(Nn),pin)
    A=J0[np.ix_(fr,fr)]; B=J0[np.ix_(fr,pin)]; Cm=J0[np.ix_(pin,fr)]; D=J0[np.ix_(pin,pin)]; schur=float(np.linalg.eigvals(D-Cm@np.linalg.solve(A,B)).real.max())
    row=dict(n=n,m=m,beta_over_beta_c=fac,fast_rate=float(t-n/(n+m)),mu=float(mu),schur_top=schur)
    for eps in (1e-5,1e-3,1e-2,1e-1):
        Dg=np.ones(Nn); Dg[pin]=eps; row[f'rate_over_eps_{eps:g}']=float(np.linalg.eigvals(Dg[:,None]*J0).real.max()/eps)
    row['ok']=bool(abs(row['rate_over_eps_1e-05']/mu-1)<=0.01 and abs(row['rate_over_eps_0.001']/mu-1)<=0.06 and abs(schur-mu)<=1e-9); rows.append(row)
out['J2']=dict(rows=rows,met=bool(all(x['ok'] for x in rows))); print('J2',out['J2']['met']); [print('  ',x) for x in rows]
g=json.load(open('round4_growth.json'))['PART1']; rows=[]
for k in ('4','15'):
    r=float(k); h=1/(2*(r+1)); lp=-(2*r+1)/(r+1)**2; rows.append(dict(r=r,h=h,h_fd=g[k]['h'],lam_prime=lp,lam_prime_fd=g[k]['lam_prime'],ok=bool(abs(h-g[k]['h'])<1e-7 and abs(lp-g[k]['lam_prime'])<1e-7)))
out['J3']=dict(rows=rows,met=bool(all(x['ok'] for x in rows))); print('J3',out['J3'])
json.dump(out,open('round5_checks.json','w'),indent=1)
