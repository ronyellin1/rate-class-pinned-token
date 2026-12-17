"""Threshold for two pinned labels at an angle theta: the small-angle law (cluster-lifetime chat, 18 Dec 2026).
THIS HEADER IS COMMITTED BEFORE THE FIRST RUN.
Setting: circle, V = I, two pinned positions at angle theta, m pinned and n free tokens on each,
symmetric reduced field f(phi) (cluster 1 at phi from its pin, cluster 2 at theta - phi).
Derivation: put phi = x*theta, beta = C/theta^2 and let theta -> 0. Up to a positive factor,
   f -> -G(x; C),   G(x; C) = x e^(-C x^2/2) - r (1-2x) e^(-C (1-2x)^2/2) - (1-x) e^(-C (1-x)^2/2),  r = n/m.
A node near the label exists iff max over x in (0, 1/2) of G is >= 0. So
   beta_c(theta) = C_c(r)/theta^2 * (1 + o(1)),   C_c(r) = the C at which max_x G(x; C) = 0.
REGISTERED PREDICTIONS (beta_c from the full reduced field, by the method of ghost_scaling_check.py):
 A1  beta_c*theta^2 is within 5 % of C_c(r) at theta = 0.2 and within 2 % at theta = 0.1, for r = 4 and 15.
 A2  beta_c depends on n and m only through r: (n, m) = (8, 2) gives the beta_c of (4, 1) within 1e-9 relative,
     at theta = 0.2 and at theta = pi/2.
Reported without a rule: the deviation at theta = pi/2 and 2pi/3, and C_c(r) for r = 1, 2, 4, 8, 15, 31, 64.
Verification of mathematics, not measurement."""
import numpy as np, json
from scipy.optimize import brentq, minimize_scalar
def G(x,C,r): return x*np.exp(-C*x*x/2)-r*(1-2*x)*np.exp(-C*(1-2*x)**2/2)-(1-x)*np.exp(-C*(1-x)**2/2)
def maxG(C,r):
    xs=np.linspace(1e-6,0.5-1e-6,4001); i=np.argmax(G(xs,C,r))
    lo=xs[max(i-1,0)]; hi=xs[min(i+1,len(xs)-1)]
    return -minimize_scalar(lambda x:-G(x,C,r),bounds=(lo,hi),method='bounded',options=dict(xatol=1e-14)).fun
def Cc(r):
    Cs=np.linspace(0.5,80,800); v=[maxG(C,r) for C in Cs]; i=min(k for k in range(len(Cs)-1) if v[k]<0<=v[k+1])
    return brentq(lambda C:maxG(C,r),Cs[i],Cs[i+1],xtol=1e-12)
def f(phi,beta,th,n,m):
    a=np.array([0.0,phi,th-phi,th]); w=np.array([m,n,n,m])*np.exp(beta*(np.cos(a-phi)-1)); return (w*np.sin(a-phi)).sum()/w.sum()
def fmin(beta,th,n,m):
    ps=np.linspace(1e-9,th/2*0.98,3001); v=[f(p,beta,th,n,m) for p in ps]; i=int(np.argmin(v))
    lo=ps[max(i-1,0)]; hi=ps[min(i+1,len(ps)-1)]
    return minimize_scalar(lambda p:f(p,beta,th,n,m),bounds=(lo,hi),method='bounded',options=dict(xatol=1e-15)).fun
def beta_c(th,n,m,guess):
    bs=np.linspace(0.3*guess,2.0*guess,400); v=[fmin(b,th,n,m) for b in bs]; i=max(k for k in range(len(bs)-1) if v[k]>0>=v[k+1])
    return brentq(lambda b:fmin(b,th,n,m),bs[i],bs[i+1],xtol=1e-11*guess)
out={'Cc':{str(r):Cc(r) for r in (1,2,4,8,15,31,64)}}
rows=[]
for n in (4,15):
    C=out['Cc'][str(n)]
    for th,name in ((0.1,'0.1'),(0.2,'0.2'),(0.5,'0.5'),(1.0,'1.0'),(np.pi/2,'pi/2'),(2*np.pi/3,'2pi/3')):
        bc=beta_c(th,n,1,C/th**2); rows.append(dict(n=n,m=1,theta=name,beta_c=bc,beta_c_theta2=bc*th*th,C_c=C,rel_dev=abs(bc*th*th-C)/C))
out['rows']=rows
dev=lambda n,name:[r['rel_dev'] for r in rows if r['n']==n and r['theta']==name][0]
out['A1']=dict(dev_02=[dev(4,'0.2'),dev(15,'0.2')],dev_01=[dev(4,'0.1'),dev(15,'0.1')],met=bool(max(dev(4,'0.2'),dev(15,'0.2'))<=0.05 and max(dev(4,'0.1'),dev(15,'0.1'))<=0.02))
a2=[]
for th in (0.2,np.pi/2):
    b1=beta_c(th,4,1,out['Cc']['4']/th**2); b2=beta_c(th,8,2,out['Cc']['4']/th**2); a2.append(abs(b1-b2)/b1)
out['A2']=dict(rel_diff=a2,met=bool(max(a2)<=1e-9))
json.dump(out,open('small_angle_law.json','w'),indent=1)
print({k:round(v,4) for k,v in out['Cc'].items()}); print(out['A1']); print(out['A2'])
for r in rows: print(r['n'],r['theta'],round(r['beta_c'],4),round(r['beta_c_theta2'],4),round(r['rel_dev'],4))
