"""Ghost / bottleneck check (cluster-lifetime chat, 18 Dec 2026).
REGISTERED BEFORE THE RUN (chat, 18 Dec; bands fixed here before first execution):
 P1  Two pinned labels at angle theta < pi, n free + m pinned tokens on each, circle, V = I:
     as beta falls through beta_c the stable point and the unstable point of the symmetric reduced
     flow merge and vanish (saddle-node). Pass: for beta slightly above beta_c two zeros of f exist in
     (0, theta/2); slightly below, none.
 P2  Below beta_c the passage time T scales as (beta_c-beta)^(-1/2).
     Pass: log-log slope over (beta_c-beta)/beta_c in [1e-5,1e-3] within -0.50 +- 0.05.
 P3  theta = pi (opposite labels): the axis state persists (pitchfork); escape time from tilt 1e-6
     scales as (beta_c-beta)^(-1) up to a log. Pass: slope within -1.0 +- 0.1, same range.
 P4  Direct simulation of the two free clusters (no symmetry imposed, asymmetric kick 1e-9) gives the
     same passage time as the integral. Pass: within 2 %.
A simulation against a formula of the same equation: verification, not measurement."""
import numpy as np, json
from scipy.optimize import brentq, minimize_scalar
from scipy.integrate import quad, solve_ivp
g=1.0
def f(phi,beta,th,n,m):
    # cluster 1 at phi, cluster 2 at th-phi, pins at 0 and th
    a=np.array([0.0,phi,th-phi,th]); w=np.array([m,n,n,m])*np.exp(beta*np.cos(a-phi))
    return g*(w*np.sin(a-phi)).sum()/w.sum()
def fmin(beta,th,n,m):
    r=minimize_scalar(lambda p:f(p,beta,th,n,m),bounds=(1e-9,th/2*0.98),method='bounded',options=dict(xatol=1e-13))
    return r.fun,r.x
def beta_c(th,n,m):
    # largest beta scanned downward where min f crosses zero
    bs=np.linspace(0.2,40,2000); v=[fmin(b,th,n,m)[0] for b in bs]
    i=max(k for k in range(len(bs)-1) if v[k]>0>=v[k+1])
    return brentq(lambda b:fmin(b,th,n,m)[0],bs[i],bs[i+1],xtol=1e-13)
def zeros(beta,th,n,m):
    ps=np.linspace(1e-9,th/2*0.98,20001); v=np.array([f(p,beta,th,n,m) for p in ps])
    return int((np.sign(v[1:])!=np.sign(v[:-1])).sum())
def T_int(beta,th,n,m,p0,p1):
    pm=fmin(beta,th,n,m)[1]
    return quad(lambda p:1/f(p,beta,th,n,m),p0,p1,points=[pm],limit=400,epsabs=0,epsrel=1e-9)[0]
def T_sim(beta,th,n,m,p0,p1):
    def rhs(t,y):
        a=np.array([0.0,y[0],y[1],th]); w0=np.array([m,n,n,m]); out=[]
        for q in (y[0],y[1]):
            w=w0*np.exp(beta*np.cos(a-q)); out.append(g*(w*np.sin(a-q)).sum()/w.sum())
        return out
    ev=lambda t,y:y[0]-p1; ev.terminal=True
    s=solve_ivp(rhs,[0,1e9],[p0,th-p0+1e-9],events=ev,rtol=1e-10,atol=1e-13,method='LSODA')
    return float(s.t_events[0][0])
def main():
    out=[]; rel=np.logspace(-5,-3,9)
    for th_name,th in (("2pi/3",2*np.pi/3),("pi/2",np.pi/2)):
        for n,m in ((4,1),(15,1)):
            bc=beta_c(th,n,m); p1=th/2*0.9
            Ts=[T_int(bc*(1-r),th,n,m,0.0,p1) for r in rel]
            slope=float(np.polyfit(np.log(rel),np.log(Ts),1)[0])
            b=bc*(1-1e-3); ti=T_int(b,th,n,m,0.0,p1); ts=T_sim(b,th,n,m,0.0,p1)
            out.append(dict(case="angle",theta=th_name,n=n,m=m,beta_c=bc,beta_c_theta2=bc*th**2,
                zeros_above=zeros(bc*1.01,th,n,m),zeros_below=zeros(bc*0.99,th,n,m),slope=slope,
                T_int_rel1em3=ti,T_sim_rel1em3=ts,rel_diff_sim=abs(ts-ti)/ti,
                P1=bool(zeros(bc*1.01,th,n,m)==2 and zeros(bc*0.99,th,n,m)==0),P2=bool(abs(slope+0.5)<=0.05),P4=bool(abs(ts-ti)/ti<=0.02)))
    th=np.pi
    for n,m in ((4,1),(15,1)):
        bc=0.5*np.log(1+2*n/m); p0=1e-6; p1=0.5
        Ts=[T_int(bc*(1-r),th,n,m,p0,p1) for r in rel]
        slope=float(np.polyfit(np.log(rel),np.log(Ts),1)[0])
        b=bc*(1-1e-3); ti=T_int(b,th,n,m,p0,p1); ts=T_sim(b,th,n,m,p0,p1)
        lam=g*(n/(n+m)-np.tanh(b))
        out.append(dict(case="opposite",theta="pi",n=n,m=m,beta_c=bc,f_at_axis=f(0.0,b,th,n,m),
            rate_formula=lam,rate_numeric=(f(1e-7,b,th,n,m))/1e-7,slope=slope,
            T_int_rel1em3=ti,T_sim_rel1em3=ts,rel_diff_sim=abs(ts-ti)/ti,
            P3=bool(abs(slope+1.0)<=0.1),P4=bool(abs(ts-ti)/ti<=0.02)))
    json.dump(out,open("ghost_scaling_check.json","w"),indent=1)
    for r in out: print({k:(round(v,5) if isinstance(v,float) else v) for k,v in r.items()})

if __name__=="__main__":
    main()
